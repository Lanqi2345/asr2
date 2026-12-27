"""命令行入口：python cli.py demo / build / train / evaluate / detect。"""
import argparse
from pathlib import Path
from config import LABELS,DATA,RESULTS,prepare_dirs,DetectionConfig
from src.dataset_builder import create_demo,scan_sources,build_dataset,TYPES
from src.train import train_model
from src.evaluate import evaluate_dataset,export_evaluation
from src.preprocessing import load_audio
from src.detectors import detect
from src.utils import load_json,dump_json

def main():
    parser=argparse.ArgumentParser(description='音频剪接研究原型（CPU / 离线）')
    sub=parser.add_subparsers(dest='command',required=True)
    demo=sub.add_parser('demo',help='模拟流程测试，不用于研究结论')
    demo.add_argument('--count',type=int,default=60)
    demo.add_argument('--full',action='store_true',help='额外训练 D/E 并评价五种方法')
    build=sub.add_parser('build')
    build.add_argument('--raw',type=Path,default=DATA/'raw')
    build.add_argument('--count',type=int,default=120)
    build.add_argument('--seed',type=int,default=42)
    build.add_argument('--types',nargs='+',choices=TYPES,default=TYPES)
    train=sub.add_parser('train')
    train.add_argument('--algorithms',nargs='+',choices=['D','E'],default=['D','E'])
    train.add_argument('--trees',type=int,default=200)
    evaluate=sub.add_parser('evaluate')
    evaluate.add_argument('--algorithms',nargs='+',choices=list('ABCDE'),default=list('ABCDE'))
    evaluate.add_argument('--split',choices=['val','test'],default='test')
    evaluate.add_argument('--tolerance',type=float,choices=[.1,.2,.5],default=.2)
    evaluate.add_argument('--frozen',action='store_true',help='确认测试参数事先固定')
    det=sub.add_parser('detect')
    det.add_argument('audio',type=Path)
    det.add_argument('--algorithm',choices=list('ABCDE'),default='C')
    args=parser.parse_args()
    prepare_dirs()
    if args.command=='demo':
        root=create_demo()
        sources,errors=scan_sources(root)
        manifest=build_dataset(sources,args.count)
        print(f'模拟来源 {len(sources)}，数据集 {len(manifest["records"])}；仅软件测试。')
        if args.full:
            for a in 'DE':
                b=train_model(manifest,a)
                print(f'{a}: {b["class_counts"]}, {b["elapsed"]:.2f}s')
            report=evaluate_dataset(manifest,list('ABCDE'))
            export_evaluation(report,RESULTS/'demo')
            print('五方案实际运行结果：results/demo/summary.csv（模拟数据，无正式效力）')
    elif args.command=='build':
        from src.real_data import real_paths
        if real_paths().ground_truth.exists() and args.raw.resolve()==real_paths().raw.resolve():
            parser.error('当前真实文稿数据禁止随机位置合成，请使用 python scripts/real_pipeline.py decode / align / generate')
        sources,errors=scan_sources(args.raw)
        for e in errors:
            print(e)
        manifest=build_dataset(sources,args.count,args.types,args.seed)
        print(f'已生成 {len(manifest["records"])} 条；清单：{LABELS}')
        for w in manifest['warnings']:
            print(w)
    elif args.command=='train':
        m=load_json(LABELS)
        for a in args.algorithms:
            b=train_model(m,a,args.trees)
            print(f'{a}: {b["class_counts"]}, {b["elapsed"]:.2f}s')
    elif args.command=='evaluate':
        if args.split=='test' and not args.frozen:
            parser.error('测试前需在验证集确定并冻结参数，然后添加 --frozen；模拟 smoke test 可用 demo --full')
        r=evaluate_dataset(load_json(LABELS),args.algorithms,tolerance=args.tolerance,split=args.split)
        export_evaluation(r,RESULTS/args.split)
        print(f'已保存到 {RESULTS/args.split}')
    elif args.command=='detect':
        r=detect(load_audio(args.audio),args.algorithm)
        dump_json(RESULTS/'detection.json',r.to_dict())
        print(r.to_dict())

if __name__=='__main__':
    main()
