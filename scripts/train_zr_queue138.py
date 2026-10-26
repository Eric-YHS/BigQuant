"""Refit the original five model heads with three additional queue inputs."""

import ast
import hashlib
from pathlib import Path


DEPENDENCY_SHA256='4942027b2b06e55ee2cbca2de8532634db5fc9f85cdc918f46b9d9fcc87ce054'
_path=Path(__file__).with_name('train_zr_full135.py')
_bytes=_path.read_bytes()
if hashlib.sha256(_bytes).hexdigest()!=DEPENDENCY_SHA256:
    raise ValueError('The complete five-head training dependency differs')
_tree=ast.parse(_bytes.decode('utf-8'))
_tree.body=[n for n in _tree.body if not
    (isinstance(n,ast.FunctionDef) and n.name=='verify_cache')
    and not (isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
             and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__')]
_run=next(n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
for _node in ast.walk(_run):
    if isinstance(_node,ast.Constant):
        if type(_node.value)is int and _node.value==135:_node.value=138
        elif isinstance(_node.value,str):_node.value=_node.value.replace('135 ordered','138 ordered').replace('full135_head_complete','queue138_head_complete')
exec(compile(_tree,str(_path),'exec'),globals())


def verify_cache(plan):
    for key in ['base_training_plan','augmentation_plan','full_trainer']:
        item=plan[key]
        if sha(item['path'])!=item['sha256']:raise ValueError('Registered queue138 dependency differs: '+key)
    if plan['full_trainer']['sha256']!=DEPENDENCY_SHA256:
        raise ValueError('Register the fixed five-head source')
    base=load_module(plan['full_trainer']['path'],'queue138_original_cache_verifier')
    base_plan=json.loads(Path(plan['base_training_plan']['path']).read_text(encoding='utf-8'))
    manifest,arrays=base.verify_cache(base_plan)
    cache=Path(plan['cache_directory'])
    if sha(cache/'manifest.json')!=plan['cache_manifest_sha256']:
        raise ValueError('The augmented feature cache manifest differs')
    augmented=json.loads((cache/'manifest.json').read_text(encoding='utf-8'))
    context=augmented['context']
    if (augmented['status']!='complete' or len(augmented['months'])!=60 or augmented['rows']!=manifest['rows']
            or context['plan_sha256']!=plan['augmentation_plan']['sha256']
            or context['base_training_plan']!=plan['base_training_plan']
            or context['base_manifest_sha256']!=base_plan['cache_manifest_sha256']
            or context['row_key_sha256']!=manifest['row_key_sha256']
            or context['features']!=manifest['context']['features']+['signed_recovery15','recovery_strength15','quote_stable_fraction15']):
        raise ValueError('The augmented features do not match the keyed base training rows')
    augmentation_plan=json.loads(Path(plan['augmentation_plan']['path']).read_text(encoding='utf-8'))
    if sha('build_queue138_cache.py')!=augmentation_plan['script_sha256']:
        raise ValueError('The registered augmentation implementation differs')
    for key in ['queue_plan','queue_state','queue_helper','model_features']:
        if context[key]!=augmentation_plan[key] or sha(context[key]['path'])!=context[key]['sha256']:
            raise ValueError('The actual queue input provenance differs: '+key)
    item=augmented['x'];path=cache/item['path']
    if Path(item['path']).name!=item['path'] or sha(path)!=item['sha256']:
        raise ValueError('The augmented model input array differs')
    x=np.load(path,mmap_mode='r')
    if list(x.shape)!=[manifest['rows'],139] or str(x.dtype)!='float32' or item['shape']!=list(x.shape):
        raise ValueError('Expected exactly138 ordered float32 features and the sampling slot')
    for first in range(0,len(x),100000):
        last=first+100000
        if (not np.array_equal(x[first:last,:135],arrays['x'][first:last,:135])
                or not np.array_equal(x[first:last,138],arrays['x'][first:last,135])
                or not np.isfinite(x[first:last,135:138]).all()):
            raise ValueError('Augmentation changed original inputs or slot identity')
    arrays['x']=x
    manifest=json.loads(json.dumps(manifest))
    manifest['context']['features']=context['features']
    manifest['context']['features_sha256']=hashlib.sha256(json.dumps(context['features'],separators=(',',':')).encode()).hexdigest()
    manifest['context']['feature_precision']+='; queue inputs: '+context['normalization']
    manifest['context']['augmentation']=context
    manifest['files']['x']=item
    return manifest,arrays


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('plan')
    run(parser.parse_args().plan)
