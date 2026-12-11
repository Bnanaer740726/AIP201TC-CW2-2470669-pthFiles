"""Render the report's loss curves directly from the twelve saved histories."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(root):
    root=Path(root)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,
        'axes.titlesize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,2,figsize=(7.05,3.18),sharex=True,sharey=True)
    for ax,method,title in zip(axes.flat,['scratch','frozen_random','frozen','finetune'],
          ['(a) From scratch','(b) Random frozen','(c) Pretrained frozen','(d) Full fine-tuning']):
        records=[json.loads((root/f'results/{method}_seed{seed}_history.json').read_text())['epochs']
                 for seed in [42,43,44]]
        epochs=np.arange(1,41)
        for key,color,label in [('train_loss','#363A3F','Training'),('val_loss','#087F78','Validation')]:
            values=np.array([[r[key] for r in run] for run in records])
            for v in values:ax.plot(epochs,v,color=color,alpha=.26,lw=.6)
            ax.plot(epochs,values.mean(0),color=color,lw=1.25,label=label)
        for epoch in [15,30]:ax.axvline(epoch,color='#B6C1C7',lw=.6,ls=(0,(3,3)),zorder=0)
        ax.set(yscale='log',xlim=(1,40),ylim=(.001,12),xticks=[1,15,30,40])
        ax.set_title(title,loc='left',pad=4)
        ax.grid(axis='y',color='#E0E3E5',lw=.5);ax.set_axisbelow(True)
        ax.tick_params(which='major',length=2.5,width=.6)
    axes[0,0].legend(frameon=False,loc='lower left',fontsize=8.5,handlelength=1.4)
    for ax in axes[1]:ax.set_xlabel('Epoch')
    fig.text(.012,.52,'Cross-entropy (log scale)',rotation=90,va='center',ha='left',fontsize=9)
    fig.subplots_adjust(left=.085,right=.99,bottom=.14,top=.94,hspace=.43,wspace=.10)
    for suffix in ['pdf','png']:
        fig.savefig(root/f'report/figures/learning_curves.{suffix}',dpi=220,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path,default=Path('.'))
    plot(parser.parse_args().output_root)
