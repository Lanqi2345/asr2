"""后台命令入口；只有显式执行 train 才会训练，展示页不会触发。"""
import argparse
from pathlib import Path
from config import LABELS,RESULTS,prepare_dirs
from src.utils import load_json,dump_json

def main():
    parser=argparse.ArgumentParser(description='音频剪接平台后台命令')
    sub=parser.add_subparsers(dest='command',required=True)
    train=sub.add_parser('train',help='手动训练 D/E')
    train.add_argument('--algorithms',nargs='+',choices=['D','E'],default=['D','E'])
    train.add_argument('--trees',type=int,default=200)
    evaluate=sub.add_parser('evaluate',help='手动批量评估')
    evaluate.add_argument('--algorithms',nargs='+',choices=list('ABCDE'),default=list('ABCDE'))
    evaluate.add_argument('--split',choices=['val','test'],default='test')
    evaluate.add_argument('--tolerance',type=float,choices=[.1,.2,.5],default=.2)
    evaluate.add_argument('--frozen',action='store_true')
    detect=sub.add_parser('detect',help='检测单个文件并导出 JSON')
    detect.add_argument('audio',type=Path)
    detect.add_argument('--algorithm',choices=list('ABCDE'),default='E')
    args=parser.parse_args()
    prepare_dirs()
    if args.command=='train':
        from src.train import train_model
        manifest=load_json(LABELS)
        for algorithm in args.algorithms:
            result=train_model(manifest,algorithm,n_estimators=args.trees)
            print(algorithm,result['class_counts'],f'{result["elapsed"]:.2f}s',flush=True)
    elif args.command=='evaluate':
        if args.split=='test' and not args.frozen:
            parser.error('测试前请在训练/验证数据上确定并冻结参数，再添加 --frozen')
        from src.evaluate import evaluate_dataset,export_evaluation
        report=evaluate_dataset(load_json(LABELS),args.algorithms,tolerance=args.tolerance,split=args.split)
        export_evaluation(report,RESULTS/args.split)
        print('评估已导出：',RESULTS/args.split)
    else:
        from src.preprocessing import load_audio
        from src.detectors import detect
        result=detect(load_audio(args.audio),args.algorithm)
        dump_json(RESULTS/'detection.json',result.to_dict())
        print('疑似点：',result.points)

if __name__=='__main__':
    main()
