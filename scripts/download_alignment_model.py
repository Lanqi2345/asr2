"""只下载对齐权重与配置，不下载示例音频；运行时使用完整本地目录。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.forced_alignment import ALIGNMENT_MODEL
from src.utils import dump_json

def main():
    from huggingface_hub import snapshot_download
    model_path=snapshot_download('funasr/fa-zh',local_dir=str(ALIGNMENT_MODEL),
                                 allow_patterns=['config.yaml','configuration.json','model.pt','am.mvn','tokens.json','seg_dict'],
                                 max_workers=2)
    dump_json(ALIGNMENT_MODEL/'download_manifest.json',{'repository':'funasr/fa-zh','local_path':str(Path(model_path).resolve()),
                                                      'usage':'known-transcript alignment only; never detection features'})
    print('Alignment model ready:',model_path)

if __name__=='__main__':
    main()
