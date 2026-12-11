"""Create the publication figure from saved subgroup metrics and paired contrasts."""
from pathlib import Path
import csv,json,argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(root):
    root=Path(root)
    with (root/'results/subgroup_results.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    contrasts=json.loads((root/'results/comparisons.json').read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,
        'axes.titlesize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,(left,right)=plt.subplots(1,2,figsize=(7.05,2.18),gridspec_kw={'width_ratios':[1.05,1]})
    methods=['frozen','finetune']
    colors=['#087F78','#616B73']
    for j,(method,color) in enumerate(zip(methods,colors)):
        means=[];sds=[]
        for species in ['cat','dog']:
            values=[100*float(r['accuracy']) for r in rows if r['method']==method and r['species']==species]
            means.append(np.mean(values));sds.append(np.std(values,ddof=1))
        left.errorbar(np.arange(2)+(j-.5)*.20,means,yerr=sds,fmt='o',ms=4.5,
                      capsize=2,elinewidth=.8,color=color,label=['F Frozen','T Fine-tuned'][j])
        for k,mean in enumerate(means):
            left.annotate(f'{mean:.2f}',(k+(j-.5)*.20,mean),xytext=(0,7 if j==0 else -13),
                          textcoords='offset points',ha='center',fontsize=8,color=color)
    left.set_xticks([0,1],['Cats\n(n=1,183)','Dogs\n(n=2,486)'])
    left.set(xlim=(-.5,1.5),ylim=(78,97),ylabel='Breed accuracy (%)')
    left.set_yticks([80,85,90,95])
    left.set_title('(a) Species breakdown',loc='left',pad=21)
    left.legend(frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(-.01,.98),
                columnspacing=.8,handletextpad=.1,fontsize=8.5)
    left.grid(axis='y',color='#E0E3E5',lw=.5);left.set_axisbelow(True)
    for j,(contrast,label) in enumerate(zip(contrasts,['F − S','F − R','T − F'])):
        y=2-j;mean=100*contrast['difference_b_minus_a'];low,high=np.array(contrast['ci95_percentile'])*100
        right.errorbar(mean,y,xerr=[[mean-low],[high-mean]],fmt='o',ms=4.5,
                       color='#087F78' if j==0 else '#555D64',capsize=2,elinewidth=.9)
        right.annotate(f'{mean:+.2f}',xy=(high,y),xytext=(5,0),textcoords='offset points',va='center',fontsize=8.5)
    right.axvline(0,color='#8B959C',lw=.7,ls=(0,(3,3)))
    right.set_yticks([2,1,0],['F − S','F − R','T − F'])
    right.set(xlim=(-5,100),ylim=(-.5,2.5),xlabel='Accuracy gain (percentage points)')
    right.set_title('(b) Paired effects, seed 42',loc='left',pad=21)
    right.grid(axis='x',color='#E0E3E5',lw=.5);right.set_axisbelow(True)
    low,high=np.array(contrasts[2]['ci95_percentile'])*100
    right.text(38,0,f'95% CI [{low:+.2f}, {high:+.2f}]',fontsize=8,va='center',color='#555D64')
    for ax in (left,right):ax.tick_params(length=2.5,width=.6)
    fig.subplots_adjust(left=.08,right=.98,bottom=.25,top=.73,wspace=.48)
    destination=root/'report/figures';destination.mkdir(parents=True,exist_ok=True)
    for suffix in ['pdf','png']:
        fig.savefig(destination/f'subgroups_and_effects.{suffix}',dpi=220,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-root',type=Path,default=Path('.'))
    plot(p.parse_args().output_root)
