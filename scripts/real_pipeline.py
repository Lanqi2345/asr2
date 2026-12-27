"""真实资料阶段入口；永不写入 ground_truth.csv。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
from src.real_data import real_paths,audit_dataset,verify_originals
from src.audio_decode import decode_dataset

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['audit','decode','align','preview','generate','approve-all','export','cv'])
    p.add_argument('--files',nargs='+')
    p.add_argument('--force',action='store_true')
    p.add_argument('--methods',nargs='+',choices=['M1','M2','M3','M4','M5'])
    p.add_argument('--speakers',nargs='+')
    p.add_argument('--topics',nargs='+')
    p.add_argument('--fold',type=int)
    p.add_argument('--frozen',action='store_true')
    p.add_argument('--accept-all',action='store_true',help='明确整体采纳当前候选，记录为用户批量决定')
    p.add_argument('--note',default='用户抽听后决定整体采纳当前候选')
    p.add_argument('--expected-count',type=int)
    args=p.parse_args()
    paths=real_paths()
    report=audit_dataset(paths)
    print({k:report[k] for k in ('actual_audio_count','normal_count','natural_count','matched_count','encoding','ready')},flush=True)
    for key in ('missing_files','missing_transcripts','duplicate_records','errors','missing_ab_pairs'):
        if report[key]:
            print(key,report[key],flush=True)
    if args.action=='decode':
        result=decode_dataset(report,paths)
        print('Decoded:',len(result['records']),'Errors:',result['errors'],flush=True)
    if args.action=='align':
        from src.utils import load_json
        from src.forced_alignment import batch_align
        decoded=load_json(paths.cache/'decoded_manifest.json')
        result=batch_align(decoded['records'],paths,names=args.files,force=args.force)
        for row in result:
            print(row['file_name'],row['alignment_status'],row.get('target_start'),row.get('target_end'),row.get('error',''),flush=True)
    if args.action in ('preview','generate'):
        from src.utils import load_json
        from src.semantic_splicing import preview_plans,generate_candidates
        records=load_json(paths.cache/'decoded_manifest.json')['records']
        plans,issues=preview_plans(records,paths,args.methods,args.speakers,args.topics)
        print('Text previews:',len(plans),'Issues:',issues,flush=True)
        if args.action=='generate':
            result=generate_candidates(plans,records,paths)
            print('Created review candidates:',result['created'],'Duplicates:',result['duplicates'],flush=True)
    if args.action=='export':
        from src.semantic_splicing import export_reviewed
        result=export_reviewed(paths,fold=args.fold)
        print('Formal records:',len(result['records']),'Approved splices:',sum(r['is_spliced'] for r in result['records']),flush=True)
    if args.action=='approve-all':
        if not args.accept_all:
            p.error('整体采纳需显式添加 --accept-all')
        from src.semantic_splicing import bulk_accept_samples,export_reviewed
        result=bulk_accept_samples(paths,args.note,args.expected_count)
        manifest=export_reviewed(paths)
        print('User acceptance:',result,'Formal records:',len(manifest['records']),flush=True)
    if args.action=='cv':
        if not args.frozen:
            p.error('运行交叉验证测试前需在训练/验证部分冻结参数，添加 --frozen')
        from src.group_cross_validation import run_group_cross_validation
        print(run_group_cross_validation(paths),flush=True)
    verify_originals(report)
    print('Original audio and Ground Truth hashes unchanged.',flush=True)

if __name__=='__main__':
    main()
