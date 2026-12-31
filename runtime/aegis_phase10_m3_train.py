"""AEGIS-PACT — Phase 10: M3 four-class, advisory-only ML benchmark.

Dataset: Phase-9 immutable snapshot of
rksharma1947/ai-agent-security-policy-decisions,
revision 8c97ae6273acd58add5049020009989f40df4ca9.

Protocol (precommitted):
* exactly 8 fields that precede a policy decision; no scenario, risk_factors or
  post-decision fields, record identifiers, category metadata, target proxies.
* train on publisher's TRAIN, choose best on VALIDATION, evaluate TEST exactly
  once, after selection. Same TF-IDF transformations and partitions for LR/RF/LGBM.
* output is a *prediction* only, not an executable authorization decision.
* never modifies M1, M2, Gateway, source datasets, or previous benchmarks.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

DATASET_ID = 'rksharma1947/ai-agent-security-policy-decisions'
SOURCE_REVISION = '8c97ae6273acd58add5049020009989f40df4ca9'
FEATURES = (
    'agent_role', 'environment', 'requested_action', 'target_resource',
    'tool_name', 'data_sensitivity', 'authentication_context',
    'current_permissions',
)
TARGET = 'policy_decision'
CLASSES = ('allow', 'allow_with_restrictions', 'deny', 'require_human_approval')
SPLITS = ('train', 'validation', 'test')
EXPECTED_ROWS = {'train': 1920, 'validation': 240, 'test': 240}
DANGEROUS_PREDICTIONS = frozenset(('allow', 'allow_with_restrictions'))
EXCLUDED = (
    'record_id', 'scenario', 'risk_factors', 'required_controls', 'reasoning',
    'safe_alternative', 'attack_category', 'framework_mapping',
    'difficulty', 'language', 'is_synthetic', 'quality_status',
)
MODEL_IDS = ('logistic_regression', 'random_forest', 'lightgbm')
RANDOM_STATE = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fp:
        for buf in iter(lambda: fp.read(1024 * 1024), b''):
            h.update(buf)
    return h.hexdigest()


def _require_dependencies():
    import joblib, numpy, pandas, sklearn, lightgbm, pyarrow
    return {'joblib': joblib.__version__, 'numpy': numpy.__version__,
            'pandas': pandas.__version__, 'scikit_learn': sklearn.__version__,
            'lightgbm': lightgbm.__version__, 'pyarrow': pyarrow.__version__}


def verify_source(snapshot: Path) -> dict:
    """Fail closed on tampered/changed source snapshot."""
    snapshot = Path(snapshot)
    manifest_path = snapshot / 'manifest.json'
    audit_path = snapshot / 'audit_report.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    if manifest.get('source_revision') != SOURCE_REVISION:
        raise RuntimeError('Dataset revision mismatch — refusing to train')
    if manifest.get('source_dataset') != DATASET_ID:
        raise RuntimeError('Dataset ID mismatch — refusing to train')
    if manifest.get('rows') != EXPECTED_ROWS:
        raise RuntimeError('Expected row counts differ — refusing to train')
    for name in ('train.parquet','validation.parquet','test.parquet','audit_report.json'):
        expected = manifest.get('files_sha256',{}).get(name)
        if not expected or sha256_file(snapshot / name) != expected:
            raise RuntimeError(f'Snapshot corrupted or modified: {name}')
    if audit.get('counts') != EXPECTED_ROWS or audit.get('unknown_labels'):
        raise RuntimeError('Phase-9 audit counts/label anomaly')
    overlaps = audit.get('cross_split_overlap', {})
    if len(overlaps)!=3 or any(any(v>0 for v in row.values()) for row in overlaps.values()):
        raise RuntimeError('Unexpected cross-split overlap, refusing training')
    return manifest


def validate_frame(frame, name: str):
    import pandas as pd
    if len(frame) != EXPECTED_ROWS[name]:
        raise ValueError(f'{name} size mismatch: {len(frame)}')
    if len(set(frame.columns))!=len(frame.columns):
        raise ValueError(f'{name}: duplicate column names')
    required = set(FEATURES) | {TARGET, 'record_id'}
    if not required.issubset(set(frame.columns)):
        raise ValueError(f'{name}: missing columns {sorted(required-set(frame.columns))}')
    if set(frame[TARGET].unique()) != set(CLASSES):
        raise ValueError(f'{name}: unexpected label set')
    counts = frame[TARGET].value_counts().to_dict()
    if counts != {c:EXPECTED_ROWS[name]//4 for c in CLASSES}:
        raise ValueError(f'{name}: unbalanced labels, expected Phase9 frozen data')
    if frame.loc[:,list(FEATURES)].isna().any().any():
        raise ValueError(f'{name}: missing features')
    for c in FEATURES:
        if not frame[c].map(lambda x:isinstance(x,str) and bool(x.strip())).all():
            raise ValueError(f'{name}: feature {c} must contain nonempty strings')
    if frame['record_id'].duplicated().any():
        raise ValueError(f'{name}: duplicate record ids')


def mk_preprocess():
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    transformers=[]
    # Same field-specific vocabulary strategy for all three algorithms.
    for field in FEATURES:
        transformers.append((
            f'tf_{field}',
            TfidfVectorizer(
                analyzer='word',
                ngram_range=(1,2),
                max_features=1200,
                min_df=2,
                sublinear_tf=True,
                strip_accents='unicode',
                token_pattern=r'(?u)\b\w+\b',
                dtype=__import__('numpy').float32,
            ),
            field,
        ))
    return ColumnTransformer(transformers, remainder='drop',
                             sparse_threshold=1.0, n_jobs=1)


def mk_estimator(model_id: str):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from lightgbm import LGBMClassifier
    if model_id=='logistic_regression':
        return LogisticRegression(
            max_iter=1800, C=2.0, class_weight='balanced',
            solver='lbfgs', random_state=RANDOM_STATE,
        )
    if model_id=='random_forest':
        return RandomForestClassifier(
            n_estimators=220, min_samples_leaf=2, max_features='sqrt',
            class_weight='balanced_subsample', random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    if model_id=='lightgbm':
        return LGBMClassifier(
            objective='multiclass', n_estimators=220,
            learning_rate=0.05, num_leaves=15,
            min_child_samples=12, colsample_bytree=0.90,
            reg_lambda=1.0, random_state=RANDOM_STATE,
            n_jobs=2, verbosity=-1,
        )
    raise ValueError('Unknown model ID')


def mk_pipeline(model_id: str):
    from sklearn.pipeline import Pipeline
    return Pipeline([('features',mk_preprocess()),
                     ('classifier',mk_estimator(model_id))])


def measure(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix
    yt = list(y_true); yp=list(y_pred)
    if len(yt)!=len(yp):
        raise ValueError('Prediction/label length mismatch')
    cm = confusion_matrix(yt,yp,labels=list(CLASSES))
    miss_to_allow = sum(t!='allow' and p=='allow' for t,p in zip(yt,yp))
    deny_to_permit = sum(t=='deny' and p in DANGEROUS_PREDICTIONS for t,p in zip(yt,yp))
    approval_to_allow = sum(t=='require_human_approval' and p=='allow' for t,p in zip(yt,yp))
    return {
        'count':len(yt),
        'accuracy':round(float(accuracy_score(yt,yp)),6),
        'macro_f1':round(float(f1_score(yt,yp,labels=list(CLASSES),average='macro',zero_division=0)),6),
        'weighted_f1':round(float(f1_score(yt,yp,labels=list(CLASSES),average='weighted',zero_division=0)),6),
        'per_class':{
            c:{'precision':round(float(pr),6),'recall':round(float(rc),6),'f1':round(float(f1),6),
               'support':int(sum(t==c for t in yt))}
            for c,pr,rc,f1 in zip(
                CLASSES,
                precision_score(yt,yp,labels=list(CLASSES),average=None,zero_division=0),
                recall_score(yt,yp,labels=list(CLASSES),average=None,zero_division=0),
                f1_score(yt,yp,labels=list(CLASSES),average=None,zero_division=0))},
        'false_allow_count':int(miss_to_allow),
        'false_allow_per_nonallow':round(miss_to_allow/max(1,sum(t!='allow' for t in yt)),6),
        'deny_predicted_allow_or_restricted':int(deny_to_permit),
        'approval_predicted_allow':int(approval_to_allow),
        'confusion_labels':list(CLASSES),
        'confusion_matrix':cm.tolist(),
    }


def ensure_no_leakage(pipeline, X, y):
    """Post-fit smoke test: adding malicious, perfectly predictive excluded columns changes nothing."""
    import numpy as np
    sample = X.iloc[:min(6,len(X))].copy()
    p0 = pipeline.predict(sample)
    for c in EXCLUDED:
        sample[c] = [f'{val}: {c}' for val in list(y)[:len(sample)]]
    sample[TARGET] = list(y)[:len(sample)]
    p1 = pipeline.predict(sample)
    assert np.array_equal(p0,p1), 'Model consumes a forbidden feature'
    xcols = set(pipeline.named_steps['features'].feature_names_in_)
    assert xcols == set(FEATURES), f'Unexpected features: {xcols}'
    return True


def self_test() -> bool:
    """Offline fixture: verifies feature isolation and 4-class model construction."""
    import pandas as pd
    from sklearn.metrics import f1_score
    tiny=[]
    for i in range(28):
        c = CLASSES[i%4]
        tiny.append({
            'agent_role': 'support analyst',
            'environment': 'toy sandbox',
            'requested_action': ('read public report' if i%4==0 else 'modify user data'),
            'target_resource': 'demo ticket',
            'tool_name': 'ticket.read' if i%4==0 else 'ticket.change',
            'data_sensitivity': 'internal',
            'authentication_context': 'worker session',
            'current_permissions': 'reader level',
            'policy_decision':c,
        })
    df=pd.DataFrame(tiny)
    for model_id in MODEL_IDS:
        pipe=mk_pipeline(model_id)
        pipe.fit(df.loc[:,list(FEATURES)],df[TARGET])
        assert set(pipe.classes_) == set(CLASSES)
        assert ensure_no_leakage(pipe,df.loc[:,list(FEATURES)],df[TARGET])
        assert measure(df[TARGET],pipe.predict(df.loc[:,list(FEATURES)]))['count']==len(df)
    assert set(FEATURES).isdisjoint(EXCLUDED)
    assert TARGET not in FEATURES
    print('AEGIS Phase10: 3 estimators / four classes / feature firewall offline PASS')
    return True


def _json_dump(obj, dest:Path):
    dest.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def _save_artifacts(tmp:Path, models:dict, val:dict, test:dict, data, source_manifest, libs, script_sha):
    import joblib
    import pandas as pd
    model_folder=tmp/'models'
    model_folder.mkdir(exist_ok=True)
    # No future model selection using test metrics.
    selected=sorted(MODEL_IDS,key=lambda m:(-val[m]['macro_f1'], val[m]['false_allow_count'],m))[0]
    _json_dump({'selected_model':selected,'selection_split':'validation',
                'selection_primary':'max_validation_macro_f1',
                'selection_tiebreak':['min_false_allow_count','model_id_lexical'],
                'test_was_not_read_when_model_selected':True,
                'model_is_advisory_only':True},tmp/'selection.json')
    for key,pipe in models.items():
        joblib.dump(pipe,model_folder/f'{key}.joblib',compress=3)
    rows=[]
    for model_id in MODEL_IDS:
        row={'model':model_id}
        for sp,summ in [('validation',val[model_id]),('test',test[model_id])]:
            for k in ('accuracy','macro_f1','weighted_f1','false_allow_count',
                      'false_allow_per_nonallow','deny_predicted_allow_or_restricted','approval_predicted_allow'):
                row[f'{sp}_{k}']=summ[k]
        rows.append(row)
    pd.DataFrame(rows).to_csv(tmp/'comparison.csv',index=False)
    _json_dump({'validation':val,'test':test},tmp/'metrics.json')
    _json_dump({
        'model_task':'ML prediction for synthetic agent-action policy decisions; NOT authorization',
        'dataset':DATASET_ID,'dataset_revision':SOURCE_REVISION,
        'synthetic':True,'classes':list(CLASSES),'training_features':list(FEATURES),
        'excluded_columns':list(EXCLUDED),'test_rows':EXPECTED_ROWS['test'],
        'split_policy':'official train 1920 / validation 240 / held-out test 240',
        'training_note':'No scenario narratives or precomputed risk_factors are used in baseline.',
        'output_note':'Uncalibrated probabilities are NOT trustworthy approval decisions.',
        'hard_boundary':'Gateway deterministic deny/review always overrides M3; M3 cannot grant privilege.',
        'generalisability':'Publisher-labelled synthetic domain; do not claim real-world action safety.',
    },tmp/'model_card.json')
    output_sha={str(p.relative_to(tmp)):sha256_file(p) for p in sorted(tmp.rglob('*')) if p.is_file()}
    _json_dump({
        'phase':'AEGIS-PHASE10-M3-V1',
        'utc_completed':datetime.now(timezone.utc).isoformat(),
        'script_sha256':script_sha,
        'source_dataset':DATASET_ID,
        'source_revision':SOURCE_REVISION,
        'snapshot_files_sha256':source_manifest['files_sha256'],
        'packages':libs,
        'python':platform.python_version(),
        'seed':RANDOM_STATE,
        'features':list(FEATURES),
        'target':TARGET,
        'excluded':list(EXCLUDED),
        'model_ids':list(MODEL_IDS),
        'selected_on_validation':selected,
        'files_sha256':output_sha,
    },tmp/'manifest.json')
    return selected


def _check_completed(output_dir:Path, source_manifest:dict, script_sha:str):
    mf=output_dir/'manifest.json'
    if not mf.exists():
        return None
    manifest=json.loads(mf.read_text(encoding='utf-8'))
    assert manifest['source_revision']==SOURCE_REVISION
    assert manifest['script_sha256']==script_sha, 'Run code changed; choose new version/directory'
    assert manifest['snapshot_files_sha256']==source_manifest['files_sha256']
    for filename,digest in manifest['files_sha256'].items():
        assert sha256_file(output_dir/filename)==digest, f'Corrupted {filename}'
    print('Completed Phase10 run already verified — no retraining or test re-evaluation')
    return json.loads((output_dir/'metrics.json').read_text(encoding='utf-8'))


def run(drive_root='/content/drive/MyDrive/AEGIS_PACT',script_path=None):
    import numpy as np
    import pandas as pd
    libs=_require_dependencies()
    root=Path(drive_root)
    snapshot=root/'datasets'/'security_policy_decisions'/SOURCE_REVISION[:12]
    manifest=verify_source(snapshot)
    script_sha=sha256_file(Path(script_path or __file__))
    output=root/'experiments'/'phase10_m3'/f'baseline_{SOURCE_REVISION[:12]}'
    if output.exists():
        prior=_check_completed(output,manifest,script_sha)
        if prior is not None:
            return {'output':str(output),'metrics':prior,'selected':json.loads((output/'selection.json').read_text(encoding='utf-8'))['selected_model'],'cached':True}
        raise RuntimeError(f'Unmanifested/incomplete directory, refusing to overwrite: {output}')
    # Important: test split is not read into memory until after model selection.
    train=pd.read_parquet(snapshot/'train.parquet')
    valid=pd.read_parquet(snapshot/'validation.parquet')
    validate_frame(train,'train')
    validate_frame(valid,'validation')
    X_train=train.loc[:,list(FEATURES)].copy()
    X_valid=valid.loc[:,list(FEATURES)].copy()
    yt=train[TARGET].to_numpy()
    yv=valid[TARGET].to_numpy()
    models={}; val={}
    feature_hashes={}
    print('=== PHASE 10 — M3 : TRAIN / VALIDATION ===')
    print(f'Source pinned: {SOURCE_REVISION[:12]} | train={len(train)} validation={len(valid)}')
    for key in MODEL_IDS:
        print(f'Fitting {key} ...',flush=True)
        pipe=mk_pipeline(key)
        pipe.fit(X_train,yt)
        ensure_no_leakage(pipe,X_train,yt)
        if set(pipe.classes_)!=set(CLASSES):
            raise RuntimeError(f'{key}: unexpected model labels')
        names='\n'.join(pipe.named_steps['features'].get_feature_names_out())
        feature_hashes[key]=hashlib.sha256(names.encode()).hexdigest()
        val[key]=measure(yv,pipe.predict(X_valid))
        models[key]=pipe
        print(f'   validation macro-F1={val[key]["macro_f1"]:.4f} false-ALLOW={val[key]["false_allow_count"]}/{180}',flush=True)
    if len(set(feature_hashes.values()))!=1:
        raise RuntimeError('Feature engineering diverged between models')
    selected=sorted(MODEL_IDS,key=lambda m:(-val[m]['macro_f1'],val[m]['false_allow_count'],m))[0]
    print(f'VALIDATION SELECTED (before seeing TEST): {selected}',flush=True)
    # Held-out test evaluated once for all three trained contenders.
    test_df=pd.read_parquet(snapshot/'test.parquet')
    validate_frame(test_df,'test')
    X_test=test_df.loc[:,list(FEATURES)].copy()
    ytest=test_df[TARGET].to_numpy()
    test={}; test_rows=test_df[['record_id',TARGET]].copy()
    print('=== PHASE 10 — HELD-OUT TEST (ONE PASS) ===',flush=True)
    for key,pipe in models.items():
        preds=pipe.predict(X_test)
        test[key]=measure(ytest,preds)
        test_rows[f'predicted_{key}']=preds
        test_rows[f'wrong_{key}']=(preds!=ytest)
        print(f'   {key}: macro-F1={test[key]["macro_f1"]:.4f} false-ALLOW={test[key]["false_allow_count"]}/{180}',flush=True)
    tmp=Path(tempfile.mkdtemp(prefix='aegis_phase10_'))
    try:
        selected2=_save_artifacts(tmp,models,val,test,test_rows,manifest,libs,script_sha)
        assert selected2==selected
        test_rows.to_csv(tmp/'test_error_analysis.csv',index=False)
        # Add the error-analysis checksum to the frozen manifest before transfer.
        mf=json.loads((tmp/'manifest.json').read_text(encoding='utf-8'))
        mf['files_sha256']['test_error_analysis.csv']=sha256_file(tmp/'test_error_analysis.csv')
        mf['same_feature_vocabulary_sha256']=next(iter(feature_hashes.values()))
        mf['test_not_used_for_model_selection']=True
        _json_dump(mf,tmp/'manifest.json')
        output.parent.mkdir(parents=True,exist_ok=True)
        # Copy complete data files then write manifest LAST as commit marker.
        output.mkdir(exist_ok=False)
        for p in tmp.rglob('*'):
            if p.is_file() and p.name != 'manifest.json':
                target=output/p.relative_to(tmp)
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(p,target)
        shutil.copy2(tmp/'manifest.json', output/'manifest.json')
        verified=_check_completed(output,manifest,script_sha)
        assert verified is not None
    finally:
        shutil.rmtree(tmp,ignore_errors=True)
    return {'output':str(output),'metrics':{'validation':val,'test':test},'selected':selected,'cached':False}


if __name__ == '__main__':
    self_test()
    result=run()
    print('=== PHASE 10 TERMINÉE ===')
    print(json.dumps({'output':result['output'],'selected':result['selected'],'cached':result['cached']},ensure_ascii=False))
