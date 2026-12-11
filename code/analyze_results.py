"""Summarize completed held-out experiments, produce figures and select audit cases."""
from pathlib import Path
import argparse
import csv
import json
import math
import textwrap
from collections import Counter
import numpy as np
from PIL import Image
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.coursework import METHODS, RUN_SEEDS, PetDataset, save_json, transform
from src.statistics import (exact_mcnemar, paired_stratified_bootstrap,
                            holm_adjust_log10, scientific_from_log10)

COLORS = {'scratch': '#363A3F', 'frozen_random': '#A5A9AD',
          'frozen': '#087F78', 'finetune': '#616B73'}
NAMES = {'scratch': 'From scratch', 'frozen_random': 'Random frozen',
         'frozen': 'Pretrained frozen', 'finetune': 'Full fine-tuning'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8.5,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 180})


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def save_figure(fig, path):
    fig.savefig(str(path) + '.pdf', bbox_inches='tight', pad_inches=0.03)
    fig.savefig(str(path) + '.png', bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)


def analyze(root, data_root):
    root, data_root = Path(root), Path(data_root)
    results, figures = root / 'results', root / 'report/figures'
    figures.mkdir(parents=True, exist_ok=True)
    rows = json.loads((results / 'test_results.json').read_text())
    info = json.loads((results / 'data_summary.json').read_text())
    manifest = json.loads((results / 'manifest.json').read_text())
    names = info['class_names']
    truth = np.array([r['label'] for r in manifest['test']])
    species = np.array([r['species'] for r in manifest['test']])
    predictions, correct = {}, {}
    species_accuracy = {method: [] for method in METHODS}
    within_species_errors = {method: [] for method in METHODS}
    error_confidences = {method: [] for method in METHODS}
    summary = {}
    subgroup_rows, class_rows = [], []
    for method in METHODS:
        selected = [r for r in rows if r['method'] == method]
        assert len(selected) == 3
        summary[method] = {'n_seeds': 3}
        for metric in ('accuracy', 'macro_recall', 'loss', 'training_seconds', 'peak_gpu_allocated_bytes'):
            values = np.array([r[metric] for r in selected])
            summary[method][metric] = {'mean': float(values.mean()), 'sample_sd': float(values.std(ddof=1)),
                                       'individual': values.tolist()}
        summary[method]['selected_epochs'] = [r['selected_epoch'] for r in selected]
        for seed in RUN_SEEDS:
            records = read_csv(results / f'{method}_seed{seed}_predictions.csv')
            assert [r['image_id'] for r in records] == [r['image_id'] for r in manifest['test']]
            assert np.array_equal([int(r['true_index']) for r in records], truth)
            pred = np.array([int(r['predicted_index']) for r in records])
            predictions[method, seed] = pred
            correct[method, seed] = pred == truth
            confidence=np.array([float(r['confidence']) for r in records])
            error_confidences[method].append(float(confidence[pred!=truth].mean()))
            predicted_species = np.asarray(info['class_species'])[pred]
            species_accuracy[method].append(float(np.mean(predicted_species == species)))
            error_mask = pred != truth
            within_species_errors[method].append(float(np.mean(predicted_species[error_mask] == species[error_mask])))
            for value, title in [(1, 'cat'), (2, 'dog')]:
                mask = species == value
                subgroup_rows.append({'method': method, 'seed': seed, 'species': title,
                                      'n': int(mask.sum()), 'accuracy': float((pred[mask] == truth[mask]).mean()),
                                      'errors': int(np.sum(pred[mask] != truth[mask]))})
            for c in range(37):
                mask = truth == c
                class_rows.append({'method': method, 'seed': seed, 'breed': names[c],
                                   'n': int(mask.sum()), 'correct': int(np.sum(pred[mask] == c)),
                                   'recall': float(np.mean(pred[mask] == c))})
        for key, values in [('species_accuracy',species_accuracy[method]),
                            ('within_species_fraction_of_errors',within_species_errors[method]),
                            ('mean_confidence_on_errors',error_confidences[method])]:
            summary[method][key]={'mean':float(np.mean(values)),
                                  'sample_sd':float(np.std(values,ddof=1)),
                                  'individual':values}
    class_effects=[]
    for c,name in enumerate(names):
        values={method:np.array([r['recall'] for r in class_rows if r['method']==method and r['breed']==name])
                for method in METHODS}
        class_effects.append({'class_index':c,'breed':name,
                              'species':'cat' if info['class_species'][c]==1 else 'dog',
                              'train_n':info['subsets']['train']['per_class'][c],
                              'test_n':int(np.sum(truth==c)),
                              **{method:float(x.mean()) for method,x in values.items()},
                              'frozen_minus_scratch':float((values['frozen']-values['scratch']).mean()),
                              'finetune_minus_frozen':float((values['finetune']-values['frozen']).mean())})
    save_json(results/'per_breed_effects.json',class_effects)
    contrasts = []
    transitions=[]
    for a, b in [('scratch', 'frozen'), ('frozen_random', 'frozen'), ('frozen', 'finetune')]:
        ca, cb = correct[a, 42], correct[b, 42]
        for group,mask in [('all',np.ones(len(truth),dtype=bool)),('cat',species==1),('dog',species==2)]:
            transitions.append({'a':a,'b':b,'seed':42,'group':group,'n':int(mask.sum()),
                                'both_correct':int(np.sum(ca & cb & mask)),
                                'a_only_correct':int(np.sum(ca & ~cb & mask)),
                                'b_only_correct':int(np.sum(~ca & cb & mask)),
                                'both_wrong':int(np.sum(~ca & ~cb & mask))})
        contrasts.append({'a': a, 'b': b, 'seed': 42, 'n_test': len(truth),
                          **exact_mcnemar(ca, cb),
                          **paired_stratified_bootstrap(ca, cb, truth)})
    adjusted = holm_adjust_log10([c['log10_p'] for c in contrasts])
    for contrast, log_p in zip(contrasts, adjusted):
        contrast['holm_adjusted_log10_p'] = log_p
        contrast['holm_adjusted_p'] = scientific_from_log10(log_p)
        contrast['family_size'] = len(contrasts)
    save_json(results / 'comparisons.json', contrasts)
    save_json(results / 'paired_transitions.json',transitions)
    save_json(results / 'summary.json', summary)
    for filename, records in [('subgroup_results.csv', subgroup_rows), ('per_breed_results.csv', class_rows)]:
        with (results / filename).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    # Pretrained-frozen errors are the audit population; selection uses no visual judgement.
    records = read_csv(results / 'frozen_seed42_predictions.csv')
    wrong = np.flatnonzero(~correct['frozen', 42])
    assert len(wrong) >= 30, 'The audit protocol expects at least 30 errors.'
    rng = np.random.default_rng(2470669)
    audit_indices = rng.choice(wrong, size=30, replace=False).tolist()
    audit_path = results / 'error_audit.csv'
    if not audit_path.exists():
        audit = [{**records[i],
                  'baseline_correct':int(correct['scratch',42][i]),
                  'finetune_predicted_class':names[predictions['finetune',42][i]],
                  'finetune_correct':int(correct['finetune',42][i]),
                  'failure_category': '', 'visual_evidence': ''} for i in audit_indices]
        with audit_path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(audit[0]))
            writer.writeheader()
            writer.writerows(audit)
    save_json(results / 'audit_selection.json', {'method': 'frozen', 'run_seed': 42,
              'selection_seed': 2470669, 'total_test_errors': len(wrong),
              'selected_indices': audit_indices, 'selected_ids': [records[i]['image_id'] for i in audit_indices]})
    assets = root / 'audit_assets'
    assets.mkdir(exist_ok=True)
    eval_transform = transform(False)
    mean, std = torch.tensor([.485,.456,.406]).view(3,1,1), torch.tensor([.229,.224,.225]).view(3,1,1)
    for page in range(6):
        fig, axes = plt.subplots(5, 2, figsize=(9.2, 14.0))
        for row, index in enumerate(audit_indices[page*5:(page+1)*5]):
            sample = records[index]
            with Image.open(data_root / 'images' / (sample['image_id']+'.jpg')) as im:
                original = im.convert('RGB')
                cropped = (eval_transform(original)*std+mean).clamp(0,1).permute(1,2,0).numpy()
                axes[row,0].imshow(original)
                axes[row,1].imshow(cropped)
            axes[row,0].set_title(sample['image_id']+'\nTrue: '+sample['true_class'].replace('_',' '),fontsize=10)
            axes[row,1].set_title('Model view: '+sample['predicted_class'].replace('_',' ')
                                  +f" ({float(sample['confidence']):.1%})",fontsize=10)
            for ax in axes[row]:
                ax.axis('off')
        fig.suptitle(f'Manual error audit {page+1}/6: original (left), exact model crop (right)', fontsize=12)
        fig.tight_layout(rect=(0,0,1,.98))
        fig.savefig(assets / f'audit_sheet_{page+1:02d}.png', dpi=150)
        plt.close(fig)
    # Every seed is visible; a shared logarithmic loss axis preserves detail across strategies.
    fig, axes = plt.subplots(2, 2, figsize=(7.05, 3.35), sharex=True, sharey=True)
    maximum = 0
    minimum = float('inf')
    for panel, (ax, method) in enumerate(zip(axes.flat, METHODS)):
        histories = [json.loads((results / f'{method}_seed{s}_history.json').read_text()) for s in RUN_SEEDS]
        for metric, color, label in [('train_loss','#4A4D51','Training'), ('val_loss','#087F78','Validation')]:
            values = np.array([[r[metric] for r in h['epochs']] for h in histories])
            assert np.all(values > 0)
            mean_curve = values.mean(axis=0)
            maximum = max(maximum, float(values.max()))
            minimum = min(minimum, float(values.min()))
            epochs = np.arange(1, values.shape[1]+1)
            for curve in values:
                ax.plot(epochs,curve,color=color,lw=.45,alpha=.25,zorder=1)
            ax.plot(epochs,mean_curve,color=color,lw=1.35,label=label,zorder=2)
        ax.set_title(f'({chr(97+panel)}) {NAMES[method]}', loc='left',pad=4)
        ax.set_yscale('log')
        for change in (15,30):
            ax.axvline(change,color='#BCC0C4',lw=.55,ls=(0,(3,3)),zorder=0)
        ax.grid(axis='y', which='major', color='#DDE0E3',lw=.5)
        ax.tick_params(length=2.5,width=.6)
        ax.set_xlim(1,40)
        ax.set_xticks([1,15,30,40])
    for ax in axes.flat:
        ax.set_ylim(10**math.floor(math.log10(minimum)),10**math.ceil(math.log10(maximum)))
    axes[0,0].legend(frameon=False,loc='lower left',handlelength=1.5,borderaxespad=.3)
    for ax in axes[-1]: ax.set_xlabel('Epoch')
    for ax in axes[:,0]: ax.set_ylabel('Cross-entropy (log scale)')
    fig.tight_layout(pad=.5,h_pad=.7,w_pad=.8)
    save_figure(fig,figures/'learning_curves')
    fig, ax = plt.subplots(figsize=(3.45,2.05))
    x = np.arange(2)
    for j, method in enumerate(METHODS):
        means, sds = [], []
        for title in ('cat','dog'):
            values = np.array([r['accuracy'] for r in subgroup_rows if r['method']==method and r['species']==title])*100
            means.append(values.mean());sds.append(values.std(ddof=1))
        positions=x+(j-1.5)*.18
        ax.errorbar(positions,means,yerr=sds,fmt='o',ms=4.5,elinewidth=.8,capsize=2,
                    markeredgewidth=.7,color=COLORS[method],label=['S','R','F','T'][j],zorder=3)
    ncat,ndog = int(np.sum(species==1)),int(np.sum(species==2))
    ax.set_xticks(x,[f'Cats (n={ncat})',f'Dogs (n={ndog})'])
    ax.set_ylabel('Breed accuracy (%)');ax.set_ylim(0,100);ax.set_xlim(-.55,1.55)
    ax.grid(axis='y',color='#DDE0E3',lw=.5);ax.set_axisbelow(True)
    ax.legend(frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.5,1.20),
              columnspacing=.9,handletextpad=.25,fontsize=8.5)
    fig.tight_layout(pad=.5)
    save_figure(fig,figures/'subgroups')
    # Paired effect sizes emphasize uncertainty and the scientific contrasts.
    fig,ax=plt.subplots(figsize=(3.45,1.8))
    contrast_labels=['F − S','F − R','T − F']
    for index,c in enumerate(contrasts):
        y=len(contrasts)-1-index
        value=c['difference_b_minus_a']*100
        low,high=np.array(c['ci95_percentile'])*100
        ax.errorbar(value,y,xerr=[[value-low],[high-value]],fmt='o',ms=4.5,
                    color='#087F78' if index==0 else '#555D64',capsize=2,elinewidth=.9)
        ax.annotate(f'{value:+.1f}',xy=(high,y),xytext=(5,0),textcoords='offset points',
                    va='center',fontsize=8.5)
    ax.axvline(0,color='#969DA4',lw=.65,ls=(0,(3,3)))
    ax.set_yticks([2,1,0],contrast_labels);ax.set_ylim(-.5,2.5)
    largest=max(c['ci95_percentile'][1]*100 for c in contrasts)
    smallest=min(0,min(c['ci95_percentile'][0]*100 for c in contrasts))
    ax.set_xlim(smallest-2,largest+9)
    ax.set_xlabel('Accuracy gain (percentage points)')
    ax.grid(axis='x',color='#E4E6E8',lw=.45);ax.set_axisbelow(True)
    fig.tight_layout(pad=.5)
    save_figure(fig,figures/'paired_effects')
    matrix = np.zeros((37,37),dtype=int)
    np.add.at(matrix,(truth,predictions['frozen',42]),1)
    np.save(results/'frozen_seed42_confusion.npy',matrix)
    pairs = [(int(matrix[i,j]),i,j) for i in range(37) for j in range(37) if i!=j and matrix[i,j]>0]
    pairs.sort(key=lambda x:(-x[0],x[1],x[2]))
    save_json(results/'confusion_pairs.json',[{'count':n,'true':names[i],'predicted':names[j],
               'same_species':info['class_species'][i]==info['class_species'][j]} for n,i,j in pairs])
    chosen = pairs[:8][::-1]
    fig,ax=plt.subplots(figsize=(7.05,2.3))
    ax.barh(range(len(chosen)),[n for n,_,_ in chosen],color='#198A82',height=.7)
    ax.set_yticks(range(len(chosen)),[names[i].replace('_',' ')+' → '+names[j].replace('_',' ') for _,i,j in chosen],fontsize=9)
    ax.set_xlabel('Misclassified test images');ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    fig.tight_layout(pad=.3)
    save_figure(fig,figures/'confusions')
    print(json.dumps({'summary':summary,'comparisons':contrasts},indent=2))
    return summary, contrasts


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path,default=Path('.'))
    parser.add_argument('--data-root',type=Path,required=True)
    args=parser.parse_args()
    analyze(args.output_root,args.data_root)
