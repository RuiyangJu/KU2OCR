import argparse
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

os.environ.setdefault('MPLCONFIGDIR', '/tmp/regionscore_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
from PIL import Image

GREEN, ORANGE, BLUE, RED = '#13875f', '#ed8b21', '#318cc9', '#c83e4d'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.unicode_minus':False,'savefig.facecolor':'white'})


def image_axis(ax, image):
    ax.imshow(image)
    ax.set_xlim(0,image.shape[1]);ax.set_ylim(image.shape[0],0)
    ax.set_axis_off()


def boxes_axis(ax, image, page):
    image_axis(ax,image)
    for line in page['lines']:
        if line.get('character_count',0)>0:
            x1,y1,x2,y2=line['line_bbox']
            ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor=BLUE,linewidth=.55,linestyle='--',alpha=.7))
        for box in line.get('boxes',[]):
            x,y,w,h=box['bbox']
            color=ORANGE if box.get('source')=='inferred' else GREEN
            ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor=color,linewidth=.75))


def description(page):
    stats=page['count_summary']
    raw=stats.get('raw_detected_count',stats['detected_count'])
    ratio=stats['missing_ratio']
    missing_text=f'{ratio:.2%}' if ratio is not None else 'N/A'
    return (f"GT {stats['total_gt_count']} | Raw {raw} | Output {stats['detected_count']} | "
            f"Inferred {stats.get('inferred_count',0)} | Remaining {stats['missing_count']}\n"
            f"Final missing {missing_text} | Limit {stats['maximum_missing_ratio']:.0%} | "
            + ('Strict page checks passed' if stats['training_eligible'] else 'Strict page checks failed'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,
                        default=Path('/home/ju/data/KU2_OCR/regionscore/predictions/pseudo_character_bbox'),
                        help='Prediction results directory (default: %(default)s)')
    parser.add_argument('--baseline',type=Path,help='Optional peak-only results for before/after comparison')
    parser.add_argument('--output',type=Path,help='Default: results/visualizations')
    parser.add_argument('--page',action='append',help='Optional saved page stem; repeatable')
    args=parser.parse_args()
    output=args.output or args.results/'visualizations';output.mkdir(parents=True,exist_ok=True)
    run=json.loads((args.results/'run.json').read_text())
    files=[args.results/'pages'/(name.removesuffix('.json')+'.json') for name in args.page] if args.page else sorted((args.results/'pages').glob('*.json'))
    pages=[(path,json.loads(path.read_text())) for path in files]
    pages=[item for item in pages if item[1]['page_status']=='processed']
    if not pages:raise ValueError('No processed pages to visualize')
    columns=2 if len(pages)>1 else 1
    rows=math.ceil(len(pages)/columns)
    overview,grid=plt.subplots(rows,columns,figsize=(10*columns,7.5*rows),squeeze=False,layout='constrained')
    overview.suptitle('Image-Supported Sequence Alignment | Full-Page Results',fontsize=19)
    for index,(path,page) in enumerate(pages,1):
        folder=output/f'{index:02d}';folder.mkdir(exist_ok=True)
        with Image.open(Path(run['images'])/page['image']) as image:original=np.asarray(image.convert('RGB'))
        before=json.loads((args.baseline/'pages'/path.name).read_text()) if args.baseline else None
        panels=3 if before else 2
        fig,axes=plt.subplots(1,panels,figsize=(9*panels,8),layout='constrained')
        fig.suptitle(f'Example {index} | '+description(page),fontsize=15)
        image_axis(axes[0],original);axes[0].set_title('Original full page (img)')
        if before:
            boxes_axis(axes[1],original,before);axes[1].set_title('Before: peak-only boxes')
        boxes_axis(axes[-1],original,page);axes[-1].set_title('After: image-supported alignment')
        fig.legend(handles=[Patch(facecolor='none',edgecolor=GREEN,label='Observed peak boxes'),
                            Patch(facecolor='none',edgecolor=ORANGE,label='Inferred boxes'),
                            Patch(facecolor='none',edgecolor=BLUE,linestyle='--',label='Source text-line bounds')],
                   loc='lower center',ncol=3,bbox_to_anchor=(.5,-.03),frameon=False)
        fig.savefig(folder/'comparison.jpg',dpi=150,bbox_inches='tight');plt.close(fig)
        heat=np.zeros(original.shape[:2],np.float32);covered=np.zeros(original.shape[:2],bool)
        for line in page['lines']:
            heat_path=args.results/'heatmaps'/(path.stem+'__bbox_'+quote(str(line['id']),safe='')+'.npz')
            if not heat_path.is_file():continue
            x1,y1,x2,y2=map(int,line['line_bbox']);region=np.load(heat_path)['region']
            if region.shape!=(y2-y1,x2-x1):raise ValueError('Heatmap shape mismatch')
            heat[y1:y2,x1:x2]=np.maximum(heat[y1:y2,x1:x2],region);covered[y1:y2,x1:x2]=True
        fig,ax=plt.subplots(figsize=(13,9),layout='constrained')
        fig.suptitle(f'Example {index} | Model Heatmap\n'+description(page),fontsize=13)
        image_axis(ax,original)
        mapped=ax.imshow(np.ma.array(heat,mask=~covered),cmap='turbo',vmin=0,vmax=1,alpha=.65)
        fig.colorbar(mapped,ax=ax,fraction=.03,pad=.015,label='Region response (fixed 0-1 scale)')
        fig.savefig(folder/'heatmap.jpg',dpi=150,bbox_inches='tight');plt.close(fig)
        ax=grid.flat[index-1];boxes_axis(ax,original,page)
        ax.set_title(f'Example {index}\n'+description(page),fontsize=12,
                     color=GREEN if page['count_summary']['training_eligible'] else RED)
        (folder/'source.json').write_text(json.dumps({'source_page':str(path),'image':page['image'],
                                                     'count_summary':page['count_summary']},indent=2)+'\n')
    for ax in list(grid.flat)[len(pages):]:ax.set_axis_off()
    overview.savefig(output/'overview.jpg',dpi=150,bbox_inches='tight');plt.close(overview)
    print(output)


if __name__=='__main__':
    main()
