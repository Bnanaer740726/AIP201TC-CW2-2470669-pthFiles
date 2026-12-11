"""Independent data, checkpoint, preprocessing and held-out prediction checks."""
import os
os.environ.setdefault('TORCH_CUDNN_V8_API_DISABLED','1')
from pathlib import Path
import argparse,csv,json,math,hashlib
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.models import resnet18
from src.coursework import PetDataset,create_model,set_seed,save_json,METHODS,RUN_SEEDS


def read_csv(path):
    with Path(path).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))


def verify(root,data_root,weight_path):
    root,data_root=Path(root),Path(data_root)
    results=root/'results'
    manifest=json.loads((results/'manifest.json').read_text())
    info=json.loads((results/'data_summary.json').read_text())
    metrics=json.loads((results/'test_results.json').read_text())
    report={'passed':False,'checks':{}}
    def passed(name,detail):
        report['checks'][name]=detail
        print('PASS',name,detail,flush=True)
    # Parse raw annotation text without calling the project parser.
    original={}
    for split in ('trainval','test'):
        items={}
        for line in (data_root/'annotations'/f'{split}.txt').read_text().splitlines():
            if not line.strip() or line.startswith('#'):continue
            name,label,species,local_id=line.split()
            items[name]=(int(label)-1,int(species))
        original[split]=items
    ids={key:{r['image_id'] for r in rows} for key,rows in manifest.items()}
    assert ids['train'].isdisjoint(ids['val'])
    assert (ids['train']|ids['val']).isdisjoint(ids['test'])
    assert ids['train']|ids['val']==set(original['trainval'])
    assert ids['test']==set(original['test'])
    for split,rows in manifest.items():
        for row in rows:
            expected=original['test' if split=='test' else 'trainval'][row['image_id']]
            assert (row['label'],row['species'])==expected
            assert info['class_names'][row['label']]==row['image_id'].rsplit('_',1)[0]
    passed('raw_labels_and_disjoint_official_splits',{'sizes':{k:len(v) for k,v in ids.items()},'classes':37})
    generator=torch.Generator().manual_seed(2470669)
    expected_val=set()
    for label in range(37):
        names=sorted(k for k,v in original['trainval'].items() if v[0]==label)
        order=torch.randperm(len(names),generator=generator).tolist()
        expected_val.update(names[i] for i in order[:round(.2*len(names))])
    assert expected_val==ids['val']
    passed('reconstructed_seeded_split',{'split_seed':2470669,'validation_memberships_match':True})
    # Uncached inference preprocessing, reconstructed from checkpoint metadata.
    def preprocess(settings,train=False):
        steps=[transforms.Resize(settings['resize_short_side'],interpolation=InterpolationMode.BILINEAR,antialias=True)]
        steps += [transforms.RandomCrop(224),transforms.RandomHorizontalFlip(.5)] if train else [transforms.CenterCrop(224)]
        return transforms.Compose(steps+[transforms.ToTensor(),transforms.Normalize(settings['mean'],settings['std'])])
    fixture_rows=[next(r for rows in manifest.values() for r in rows if r['label']==c) for c in range(37)]
    unusual=json.loads((results/'image_format_audit.json').read_text())['non_RGB']
    fixture_rows += [next(r for rows in manifest.values() for r in rows if r['image_id']==name) for name,_,_ in unusual]
    for training in (False,True):
        dataset=PetDataset(data_root,fixture_rows,training)
        pipeline=preprocess(info['preprocessing'],training)
        for index,row in enumerate(fixture_rows):
            set_seed(179)
            actual,label=dataset[index]
            set_seed(179)
            with Image.open(data_root/'images'/row['filename']) as image:
                expected=pipeline(image.convert('RGB'))
            assert torch.equal(actual,expected),(training,row['image_id'])
            assert label==row['label']
            set_seed(179)
            repeated,_=dataset[index]
            assert torch.equal(actual,repeated)
    passed('cached_and_uncached_preprocessing',{'cases':len(fixture_rows),'all_breeds':True,'RGBA_included':3,'training_and_eval_identical':True})
    # The original 2021 weight file predates stored BatchNorm counters. Load it
    # through the architecture so the comparison uses the same canonical state
    # (including default counters) as torchvision's pretrained-model loader.
    source_raw=torch.load(weight_path,map_location='cpu',weights_only=True)
    source_model=resnet18(weights=None)
    source_model.load_state_dict(source_raw,strict=True)
    source=source_model.state_dict()
    selections=[]
    for method in METHODS:
        for seed in RUN_SEEDS:
            stem=f'{method}_seed{seed}'
            checkpoint=torch.load(root/'models'/(stem+'.pth'),map_location='cpu',weights_only=True)
            history=json.loads((results/(stem+'_history.json')).read_text())
            state=checkpoint['state_dict']
            assert history['completed_epochs']==40 and len(history['epochs'])==40
            selected=min(range(40),key=lambda i:history['epochs'][i]['val_loss'])+1
            assert selected==checkpoint['selected_epoch']==history['best_epoch']
            assert abs(history['epochs'][selected-1]['val_loss']-checkpoint['validation_loss'])<1e-10
            assert checkpoint['class_names']==info['class_names'] and checkpoint['class_species']==info['class_species']
            assert tuple(state['fc.weight'].shape)==(37,512)
            lr=1e-4 if method=='finetune' else 1e-3
            for row in history['epochs']:
                expected_lr=lr*(.1**((row['epoch']-1)//15))
                assert math.isclose(row['lr'],expected_lr,rel_tol=1e-10)
                assert np.isfinite([row['train_loss'],row['val_loss'],row['train_accuracy'],row['val_accuracy']]).all()
            if method=='frozen':
                assert all(torch.equal(value,source[key]) for key,value in state.items() if not key.startswith('fc.'))
            if method=='frozen_random':
                set_seed(seed);initial=create_model('frozen_random',pretrained=False).state_dict()
                assert all(torch.equal(value,initial[key]) for key,value in state.items() if not key.startswith('fc.'))
                assert not torch.equal(state['fc.weight'],initial['fc.weight'])
            if method in {'scratch','finetune'}:
                initial_batches=int(source['bn1.num_batches_tracked']) if method=='finetune' else 0
                assert int(state['bn1.num_batches_tracked'])==initial_batches+selected*math.ceil(2944/64)
                assert not torch.equal(state['conv1.weight'],source['conv1.weight'])
            saved=torch.load(results/(stem+'_probabilities.pt'),map_location='cpu',weights_only=True)
            probabilities=saved['probabilities'].numpy();labels=saved['labels'].numpy()
            records=read_csv(results/(stem+'_predictions.csv'))
            assert [r['image_id'] for r in records]==[r['image_id'] for r in manifest['test']]
            assert np.array_equal(labels,[r['label'] for r in manifest['test']])
            pred=probabilities.argmax(1)
            assert np.array_equal(pred,[int(r['predicted_index']) for r in records])
            assert np.allclose(probabilities.sum(1),1,atol=2e-6)
            assert np.allclose(probabilities.max(1),[float(r['confidence']) for r in records],atol=1e-7)
            row=next(r for r in metrics if r['method']==method and r['seed']==seed)
            accuracy=float(np.mean(pred==labels))
            recall=float(np.mean([np.mean(pred[labels==c]==c) for c in range(37)]))
            assert abs(accuracy-row['accuracy'])<1e-7 and abs(recall-row['macro_recall'])<1e-7
            assigned=probabilities[np.arange(len(labels)),labels]
            assert np.all(assigned>0)
            ce=float(-np.log(assigned).mean())
            assert abs(ce-row['loss'])<2e-5,(stem,ce,row['loss'])
            selections.append({'method':method,'seed':seed,'selected_epoch':selected,'accuracy':accuracy})
            print('PASS checkpoint_and_metrics',stem,flush=True)
    passed('all_twelve_checkpoints_and_metrics',{'checkpoint_count':12,'frozen_trunks_exactly_unchanged':True,
           'random_frozen_trunks_match_seeded_initialization':True,'BN_update_counts_match_training_batches':True,
           'minimum_validation_CE_selection':True,'independent_probability_metrics_match':True,'selections':selections})
    class IndependentTestData(Dataset):
        def __init__(self,rows,settings):self.rows=rows;self.transform=preprocess(settings)
        def __len__(self):return len(self.rows)
        def __getitem__(self,index):
            row=self.rows[index]
            with Image.open(data_root/'images'/row['filename']) as image:x=self.transform(image.convert('RGB'))
            return x,row['label']
    fresh=[]
    for method in ('scratch','frozen','finetune'):
        checkpoint=torch.load(root/'models'/f'{method}_seed42.pth',map_location='cpu',weights_only=True)
        model=resnet18(weights=None);model.fc=nn.Linear(512,37);model.load_state_dict(checkpoint['state_dict']);model.cuda().eval()
        loader=DataLoader(IndependentTestData(manifest['test'],checkpoint['preprocessing']),batch_size=64,num_workers=4,shuffle=False)
        outputs=[]
        with torch.inference_mode():
            for x,_ in loader:outputs.append(model(x.cuda()).softmax(1).cpu())
        actual=torch.cat(outputs)
        saved=torch.load(results/f'{method}_seed42_probabilities.pt',map_location='cpu',weights_only=True)['probabilities']
        disagreements=int((actual.argmax(1)!=saved.argmax(1)).sum())
        difference=float((actual-saved).abs().max())
        assert disagreements==0 and difference<2e-5,(method,disagreements,difference)
        fresh.append({'method':method,'n':len(actual),'prediction_disagreements':disagreements,'max_probability_difference':difference})
        print('PASS fresh_full_test_prediction',method,fresh[-1],flush=True)
        del model
    passed('independent_reloaded_full_test_predictions',fresh)
    report['passed']=True
    save_json(results/'implementation_audit.json',report)
    print('ALL IMPLEMENTATION CHECKS PASSED',flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--pretrained-weight',type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(4)
    verify(args.output_root,args.data_root,args.pretrained_weight)
