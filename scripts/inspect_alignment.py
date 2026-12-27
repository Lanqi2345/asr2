"""导出真实对齐片段供回听；验证 P+T+S 逐采样还原，不自动替代人工审核。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import numpy as np
import soundfile as sf
from src.real_data import real_paths
from src.forced_alignment import read_alignments,partition_pcm
from src.dataset_visualization import alignment_figure
from src.utils import dump_json

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--files',nargs='+',default=['1-1-A.m4a','1-1-B.m4a'])
    args=parser.parse_args()
    paths=real_paths()
    output=[]
    for r in read_alignments(paths):
        if r['file_name'] not in args.files:
            continue
        if r['alignment_status']!='success':
            raise ValueError(f'{r["file_name"]} 尚未真实对齐成功')
        data,sr=sf.read(r['decoded_path'],dtype='int16')
        parts=partition_pcm(data,r['target_start_sample'],r['target_end_sample'])
        assert np.array_equal(np.concatenate(parts),data)
        root=paths.cache/'alignment_audit'/Path(r['file_name']).stem
        root.mkdir(parents=True,exist_ok=True)
        for name,y in zip(['P','T','S'],parts):
            sf.write(root/f'{name}.wav',y,sr,subtype='PCM_16')
        figure=alignment_figure(data.astype(float)/32768,r['target_start_sample'],r['target_end_sample'])
        figure.update_layout(title=r['file_name']+' · '+r['target_text'])
        figure.write_html(root/'alignment.html',include_plotlyjs=True)
        entry=dict(file_name=r['file_name'],target_text=r['target_text'],start=r['target_start'],end=r['target_end'],
                   start_sample=r['target_start_sample'],end_sample=r['target_end_sample'],
                   sample_exact_reconstruction=True,part_samples=[len(y) for y in parts],
                   target_audio=str((root/'T.wav').resolve()),review_status='待人工回听审核')
        output.append(entry)
        print(entry,flush=True)
    dump_json(paths.cache/'alignment_audit'/'inspection.json',output)

if __name__=='__main__':
    main()
