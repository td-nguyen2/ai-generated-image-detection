# Paste this entire file into a NEW Kaggle code cell if imported cells do not run.
# Requires the same three Inputs. Runs the 16 active verification cells in order.
# The 130 archived research cells remain in the notebook for reference.


# Original notebook position: 2

print('[1/16] Setup and evidence verification — START', flush=True)
from pathlib import Path, PurePosixPath
import os, sys, json, hashlib, zipfile, shutil, gc, random, time, platform, gzip
import numpy as np
import pandas as pd
from IPython.display import display, Image as DisplayImage, FileLink
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, average_precision_score, confusion_matrix, log_loss)
import matplotlib.pyplot as plt

INPUT_ROOT = None  # Optional: exact path to extracted dataset folder or ZIP
RUN_WEB_SMOKE = True
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
WORK = Path(os.environ.get("AI_PROJECT_WORK", "/kaggle/working/ai_detection_final" if Path("/kaggle/working").exists() else "./ai_detection_final")).resolve()
WORK.mkdir(parents=True, exist_ok=True)
OUT = WORK / "week12_outputs"
OUT.mkdir(exist_ok=True)

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def discover():
    if INPUT_ROOT is not None:
        return Path(INPUT_ROOT).resolve()
    if os.environ.get("AI_PROJECT_INPUT"):
        return Path(os.environ["AI_PROJECT_INPUT"]).resolve()
    root = Path("/kaggle/input")
    hits = sorted({p.parent for p in root.rglob("project_evidence_index.json")}) if root.exists() else []
    if len(hits)==1: return hits[0]
    if len(hits)>1: raise RuntimeError("Several evidence folders found; set INPUT_ROOT.")
    zips = sorted(root.rglob("AI_Image_Detection_Evidence_Light.zip")) if root.exists() else []
    local = Path("AI_Image_Detection_Evidence_Light.zip")
    if local.is_file(): zips.append(local.resolve())
    if len(zips)!=1: raise FileNotFoundError("Attach exactly one AI_Image_Detection_Evidence_Light.zip (or extracted contents) as Kaggle Input.")
    return zips[0]

def safe_extract(zpath):
    target = WORK / "evidence"
    with zipfile.ZipFile(zpath) as z:
        names=z.namelist()
        if len(names)!=len(set(names)): raise ValueError("Duplicate archive member")
        for name in names:
            p=PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or "\\" in name:
                raise ValueError(f"Unsafe archive path: {name}")
        index=json.loads(z.read("project_evidence_index.json"))
        for name,expected in index["files"].items():
            if name not in names:
                if name.endswith(".pt") or name == "literature_ufd/source/models/clip/bpe_simple_vocab_16e6.txt.gz": continue
                raise FileNotFoundError(f"Missing archive member: {name}")
            path=target/name
            if path.is_file() and digest(path)==expected: continue
            path.parent.mkdir(parents=True,exist_ok=True)
            temp=path.with_suffix(path.suffix+".tmp")
            with z.open(name) as src, open(temp,"wb") as dst: shutil.copyfileobj(src,dst)
            if digest(temp)!=expected: raise ValueError(f"Archive hash mismatch: {name}")
            temp.replace(path)
        unpacked="literature_ufd/source/models/clip/bpe_simple_vocab_16e6.txt"
        if unpacked in names:
            path=target/unpacked
            path.parent.mkdir(parents=True,exist_ok=True)
            with z.open(unpacked) as src, open(path,"wb") as dst: shutil.copyfileobj(src,dst)
        (target/"project_evidence_index.json").write_bytes(z.read("project_evidence_index.json"))
    return target

source=discover()
DATA=safe_extract(source) if source.is_file() else source
assert digest(DATA/"project_evidence_index.json")=="4bb028ee6ca9d1798ea081854f958053fd68792f6bfdb82f9cf6f2b1e6da3c18", "Evidence index differs from the distributed input."
INDEX=json.loads((DATA/"project_evidence_index.json").read_text())
assert INDEX["schema"]=="ai-image-detection-evidence-v1"
# Resolve large weights from the existing Kaggle Inputs, without copying them unless zipped.
MODEL_ROOTS = [Path("/kaggle/input")]
if not Path("/kaggle/input").exists(): MODEL_ROOTS.append(Path.cwd())
if os.environ.get("AI_PROJECT_MODEL_ROOTS"):
    MODEL_ROOTS.extend(Path(p) for p in os.environ["AI_PROJECT_MODEL_ROOTS"].split(os.pathsep) if p)
MODEL_ROOTS = list(dict.fromkeys(p.resolve() for p in MODEL_ROOTS if p.exists()))
MODEL_NAMES = {
    "week05/models/cnn_resnet18_week4.pt": {"cnn_resnet18_week4.pt", "cnn_resnet18_v1.pt", "final_model.pt"},
    "week08/control_full.pt": {"control_full.pt"},
    "week08/crop_train_v1.pt": {"crop_train_v1.pt"},
}
RESOLVED = {}
CONTENT_VERIFIED = []
OPTIONAL_UNVERIFIED = []
# This vocabulary is historical UniversalFakeDetect source, not an input
# to the active metric or web-inference cells. Kaggle may unpack nested .gz.
VOCAB = "literature_ufd/source/models/clip/bpe_simple_vocab_16e6.txt.gz"
VOCAB_CONTENT_SHA256 = "67603cfda2e032ad77b5f8808af37789d590db664b26df8705d2bf8b3c553fc8"

def resolve_historical_vocab(f):
    for candidate in (f, f.with_suffix("")):
        if not candidate.is_file():
            continue
        if digest(candidate)==VOCAB_CONTENT_SHA256:
            return candidate
        try:
            with gzip.open(candidate,"rb") as stream:
                h=hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024*1024), b""):
                    h.update(chunk)
            if h.hexdigest()==VOCAB_CONTENT_SHA256:
                return candidate
        except (OSError, EOFError):
            pass
    return None
def resolve_weight(name, expected):
    candidates = set()
    for folder in MODEL_ROOTS:
        for basename in MODEL_NAMES[name]:
            candidates.update(p for p in folder.rglob(basename) if p.is_file())
    for p in sorted(candidates):
        if digest(p)==expected: return p
    # Also accept previously downloaded ZIPs, including Kaggle inputs left compressed.
    archive_names = {"week4_report_outputs.zip", "week5_report_outputs.zip",
                     "week8_report_outputs.zip", "week9_report_outputs.zip",
                     "week9_web_final.zip", "AI_Image_Detection_Input.zip"}
    archives = set()
    for folder in MODEL_ROOTS:
        for basename in archive_names:
            archives.update(p for p in folder.rglob(basename) if p.is_file())
    for p in sorted(archives):
        with zipfile.ZipFile(p) as z:
            for member in z.infolist():
                if PurePosixPath(member.filename).name not in MODEL_NAMES[name]: continue
                dest = WORK / "weights" / Path(name).name
                dest.parent.mkdir(exist_ok=True)
                temp = dest.with_suffix(".tmp")
                with z.open(member) as src, open(temp,"wb") as dst: shutil.copyfileobj(src,dst)
                if digest(temp)==expected:
                    temp.replace(dest)
                    return dest
                temp.unlink()
    raise FileNotFoundError(f"Missing SHA-verified checkpoint {name}. Add w5-report and w9_w8 output (Week 8 report) to Kaggle Input.")
for name, expected in INDEX["files"].items():
    f=DATA/name
    if f.is_file() and digest(f)==expected:
        RESOLVED[name]=f
    elif name in MODEL_NAMES:
        RESOLVED[name]=resolve_weight(name, expected)
        print("Restored checkpoint:", name, "from", RESOLVED[name])
    elif name == VOCAB:
        alternate=resolve_historical_vocab(f)
        if alternate is not None:
            RESOLVED[name]=alternate
            CONTENT_VERIFIED.append(name)
            print("PASS: Historical UFD vocabulary content SHA-256 verified (archive representation differs).")
        else:
            OPTIONAL_UNVERIFIED.append(name)
            print("NOTE: Historical UFD vocabulary unavailable or changed; excluded from active audit. No evaluation input is skipped.")
    else:
        raise ValueError(f"Missing or changed evidence: {name}")
for name,target in INDEX["aliases"].items():
    assert target in RESOLVED, f"Unresolved alias: {name}"
def artifact(name):
    return RESOLVED[INDEX["aliases"].get(name,name)]
def csv(name, **kwargs): return pd.read_csv(artifact(name), **kwargs)
def js(name): return json.loads(artifact(name).read_text(encoding="utf8"))
def show_image(name): display(DisplayImage(filename=str(artifact(name)),width=850))
print(f"Verified {len(RESOLVED)-len(CONTENT_VERIFIED)}/{len(INDEX['files'])} exact file SHA-256 hashes; "
      f"{len(CONTENT_VERIFIED)} verified by decompressed content; "
      f"{len(OPTIONAL_UNVERIFIED)} optional historical files unverified; "
      f"{len(INDEX['aliases'])} duplicate artifacts resolved.")
print("Evidence:", DATA)
CHECKS=[]
def passed(name, detail):
    CHECKS.append({"check":name,"status":"PASS","detail":str(detail)})
    print("PASS:",name,detail)
passed("Evidence integrity", f"{len(RESOLVED)} verified (including {len(CONTENT_VERIFIED)} content-only); all required active inputs verified")
if OPTIONAL_UNVERIFIED:
    CHECKS.append({"check":"Historical literature vocabulary", "status":"SKIPPED", "detail":"Optional source file not verified: "+", ".join(OPTIONAL_UNVERIFIED)})
print('[1/16] Setup and evidence verification — DONE', flush=True)


# Original notebook position: 31

print('[2/16] Week 3 - data audit — START', flush=True)
m3=csv("week03/manifest_v1.csv",dtype={"phash":str})
m=csv("week05/data/manifest_v2_224.csv",dtype={"phash":str})
assert digest(artifact("week05/data/manifest_v2_224.csv"))=="a37b155d8a005e43af731665d5bc6c32e065985476b1da03197cd28be7ae706e"
for frame in (m3,m):
    assert len(frame)==4000 and frame.image_id.is_unique and frame.sha256.is_unique
    assert set(frame.label)=={0,1}
    counts=pd.crosstab(frame.split,frame.label).reindex(["train","validation","test"])
    assert counts.to_numpy().tolist()==[[1400,1400],[300,300],[300,300]]
    fake=frame[frame.label==1]
    assert set(fake.loc[fake.split=="test","generator_group"]).isdisjoint(fake.loc[fake.split!="test","generator_group"])
cols=["image_id","label","split","sha256"]
pd.testing.assert_frame_equal(m3[cols].sort_values("image_id").reset_index(drop=True),m[cols].sort_values("image_id").reset_index(drop=True))
assert m.processed_sha256.is_unique
display(counts)
passed("Locked data splits", "4000 unique images; generator group held out")
print('[2/16] Week 3 - data audit — DONE', flush=True)


# Original notebook position: 33

print('[3/16] Shared evaluation functions — START', flush=True)
def metrics(frame, threshold):
    y=frame.label.to_numpy(dtype=int)
    s=frame.score_ai.to_numpy(dtype=float)
    assert set(y)=={0,1} and np.isfinite(s).all() and ((0<=s)&(s<=1)).all()
    pred=(s>=threshold).astype(int)
    if "predicted_label" in frame: assert np.array_equal(pred,frame.predicted_label.to_numpy(dtype=int))
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    return dict(n=len(y),accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average="macro"),
        macro_precision=precision_score(y,pred,average="macro",zero_division=0),
        macro_recall=recall_score(y,pred,average="macro",zero_division=0),
        ai_precision=precision_score(y,pred,zero_division=0),ai_recall=recall_score(y,pred,zero_division=0),
        ai_f1=f1_score(y,pred,zero_division=0),roc_auc=roc_auc_score(y,s),average_precision=average_precision_score(y,s),
        tn=tn,fp=fp,fn=fn,tp=tp,false_positive_rate=fp/(tn+fp))
def labels_match(frame, reference, idcol):
    assert frame[idcol].is_unique
    match=frame[[idcol,"label"]].merge(reference[[idcol,"label"]],on=idcol,validate="one_to_one",suffixes=("_pred","_ref"))
    assert len(match)==len(frame)==len(reference) and match.label_pred.eq(match.label_ref).all()
def verify_row(g,row,t,extra=None):
    v=metrics(g,float(t))
    for k,x in v.items():
        if k in row and pd.notna(row[k]):
            assert np.isclose(x,float(row[k]),atol=1e-8,rtol=0),f"{k}: {x} != {row[k]} ({extra})"
    if "ap" in row: assert np.isclose(v["average_precision"],row["ap"],atol=1e-8)
    return v
def audit_table(pred,ref,keys,idcol,threshold_col="threshold",label_reference=None):
    rows=[]
    for _,r in ref.iterrows():
        mask=np.ones(len(pred),dtype=bool)
        for k in keys: mask &= pred[k].eq(r[k]).to_numpy()
        g=pred.loc[mask]
        assert len(g) and g[idcol].is_unique,(keys,r.to_dict())
        if label_reference is not None: labels_match(g,label_reference,idcol)
        t=float(r[threshold_col])
        if threshold_col in g: assert np.allclose(g[threshold_col],t)
        rows.append({**{k:r[k] for k in keys},"threshold":t,**verify_row(g,r,t,keys)})
    return pd.DataFrame(rows)
def save_table(df,name):
    df.to_csv(OUT/name,index=False);display(df.round(5))
val=m[m.split=="validation"];test=m[m.split=="test"]
methods={"ResNet-18":("resnet18",0.5),"CLIP":("clip",0.25),"DINOv2":("dinov2",0.4)}
print('[3/16] Shared evaluation functions — DONE', flush=True)


# Original notebook position: 50

print('[4/16] Week 4 - baseline validation — START', flush=True)
initial=csv("week04/week4_validation_summary.csv")
files={"ResNet-18":"cnn_resnet18_v1","CLIP":"clip_vit_b32_linear_v1","DINOv2":"dinov2_vits14_linear_v1"}
rows=[]
for _,r in initial.iterrows():
    g=csv(f"week04/{files[{"CLIP ViT-B/32 + LR":"CLIP","DINOv2 ViT-S/14 + LR":"DINOv2"}.get(r.method,r.method)]}_validation.csv").merge(val[["image_id","label"]],on="image_id",validate="one_to_one")
    labels_match(g,val,"image_id")
    v=verify_row(g,r,.5,r.method)
    for old,new in [("precision","ai_precision"),("recall","ai_recall"),("f1","ai_f1")]:
        assert np.isclose(r[old],v[new],atol=1e-8)
    rows.append({"method":r.method,**v})
save_table(pd.DataFrame(rows),"week04_initial_validation.csv")
passed("Week 4 validation","3 x 600 archived predictions")
print('[4/16] Week 4 - baseline validation — DONE', flush=True)


# Original notebook position: 70

print('[5/16] Week 5 - model selection and literature evaluation — START', flush=True)
p5=js("week05/configs/evaluation_protocol_v2.json")
assert p5["dataset"]["manifest_sha256"]==digest(artifact("week05/data/manifest_v2_224.csv"))
assert p5["selection"]["test_used_for_model_or_threshold_selection"] is False
model_files={"ResNet-18":"cnn_resnet18_week4.pt","CLIP":"clip_linear_C10.joblib","DINOv2":"dinov2_linear_C0.1.joblib"}
for method,filename in model_files.items():
    entry=p5["models"][method]
    assert entry["threshold"]==methods[method][1]
    assert digest(artifact("week05/models/"+filename))==entry["checkpoint_sha256"]
p=csv("week05/results/selected_validation_predictions.csv")
r=csv("week05/results/selected_validation_metrics.csv")
p=p.rename(columns={"selected_threshold":"threshold"})
save_table(audit_table(p,r,["method"],"image_id",label_reference=val),"week05_locked_validation.csv")
pr=csv("literature_cnn/group/group_progan_summary.csv")
rows=[]
for _,r in pr.iterrows():
    slug={"ResNet-18":"resnet18","CLIP":"clip","DINOv2":"dinov2"}[r.method]
    g=csv(f"literature_cnn/group/{slug}_progan_predictions.csv")
    assert g.path.is_unique and len(g)==8000 and g.label.value_counts().to_dict()=={0:4000,1:4000}
    rows.append({"method":r.method,**verify_row(g,r,r.threshold_locked,r.method)})
save_table(pd.DataFrame(rows),"week05_progan_baselines.csv")
print("Author CNNDetection (archived):",artifact("literature_cnn/official/blur_jpg_prob0.5.csv").read_text())
display(pd.DataFrame([js("literature_ufd/results/official_metrics.json")])[["method","n_images","accuracy","average_precision"]])
passed("Week 5 baseline and ProGAN","Frozen checkpoint hashes; 1,800 + 24,000 predictions")
print('[5/16] Week 5 - model selection and literature evaluation — DONE', flush=True)


# Original notebook position: 101

print('[6/16] Week 6 - development analysis — START', flush=True)
dev=csv("week06/analysis_manifest_w6.csv")
assert digest(artifact("week06/analysis_manifest_w6.csv"))=="d6df3b9cfa8ca76efebc43b611d3efb2f3c71ddbcd0b5d4c1a99cd481d6562f3"
assert dev.image_id.is_unique and len(dev)==300
print(pd.crosstab(dev.analysis_set,dev.label))
def dev_group(g,name):
    return g[g.analysis_set.isin(["shared_real",name])]
def dev_audit(pred,ref,keys,splitcol,thresholds):
    rows=[]
    for _,r in ref.iterrows():
        mask=np.ones(len(pred),bool)
        for k in keys:mask &= pred[k].eq(r[k]).to_numpy()
        g=dev_group(pred.loc[mask],r[splitcol])
        labels_match(g,dev_group(dev,r[splitcol]),"image_id")
        t=thresholds(r)
        rows.append({**{k:r[k] for k in keys},splitcol:r[splitcol],**verify_row(g,r,t,keys)})
    return pd.DataFrame(rows)
p6=pd.concat([csv(f"week06/{slug}_w6_predictions.csv").assign(model=name) for name,(slug,t) in methods.items()],ignore_index=True)
r6=csv("week06/error_analysis/comparison.csv")
save_table(dev_audit(p6,r6,["model"],"set",lambda r:r.threshold),"week06_source_comparison.csv")
display(csv("week06/error_analysis/errors_by_source.csv"))
show_image("week06/error_analysis/confusion_matrices.png")
show_image("week06/error_analysis/error_examples.png")
passed("Week 6 source analysis","6 matched development comparisons")
print('[6/16] Week 6 - development analysis — DONE', flush=True)


# Original notebook position: 116

print('[7/16] Week 7 - robustness — START', flush=True)
rows=[]
for name,(slug,t) in methods.items():
    p=csv(f"week07/{slug}_robustness_predictions.csv")
    r=csv(f"week07/{slug}_robustness_summary.csv")
    v=dev_audit(p,r,["condition"],"set",lambda _:t).assign(model=name)
    rows.append(v)
save_table(pd.concat(rows,ignore_index=True),"week07_robustness.csv")
passed("Week 7 robustness","3 models x 6 conditions x 2 analysis sets")
print('[7/16] Week 7 - robustness — DONE', flush=True)


# Original notebook position: 124

print('[8/16] Week 8 - improvement — START', flush=True)
r8=csv("week08/validation_and_dev_metrics.csv")
rows=[]
for arm in r8.arm.unique():
    p=csv(f"week08/{arm}_validation.csv")
    rr=r8[(r8.arm==arm)&(r8.split=="validation")].iloc[0]
    labels_match(p,val,"image_id")
    rows.append({"arm":arm,"split":"validation",**verify_row(p,rr,.5,arm)})
    d=csv(f"week08/{arm}_development.csv").assign(arm=arm)
    v=dev_audit(d,r8[(r8.arm==arm)&(r8.split!="validation")],["arm"],"split",lambda _:.5)
    rows.extend(v.to_dict("records"))
save_table(pd.DataFrame(rows),"week08_controlled_training.csv")
criteria8=js("week08/criteria_check.json")
print(json.dumps(criteria8,indent=2))
assert criteria8["meets_all_week7_criteria"] is False
passed("Week 8 improvement","Crop hypothesis not supported")
print('[8/16] Week 8 - improvement — DONE', flush=True)


# Original notebook position: 133

print('[9/16] Week 9 - ablation — START', flush=True)
p=csv("week09/ablation_dev_predictions.csv");r=csv("week09/ablation_dev_metrics.csv")
save_table(dev_audit(p,r,["variant"],"split",lambda _:.5),"week09_ablation.csv")
cfg=js("week09/final_config.json")
assert cfg["final_test_used"] is False and cfg["threshold"]==.5
assert digest(artifact("week09/final_model.pt"))==cfg["checkpoint_sha256"]
p=csv("week09/final_validation_predictions.csv")
labels_match(p,val,"image_id")
v=verify_row(p,cfg["validation_metrics"],cfg["threshold"])
print("Frozen validation:",v)
display(csv("week09/ablation_dev_effects.csv"))
passed("Week 9 ablation and checkpoint","Full-image baseline selected on validation")
print('[9/16] Week 9 - ablation — DONE', flush=True)


# Original notebook position: 141

print('[10/16] Week 10 - final evaluation — START', flush=True)
p10=csv("week10/final_evaluation/final_test_predictions.csv")
r10=csv("week10/final_evaluation/final_test_metrics.csv")
v10=audit_table(p10,r10,["run_id"],"image_id",label_reference=test)
save_table(v10,"week10_final_test.csv")
seed=r10[r10.seed.notna()]
stability=[]
for name,g in seed.groupby("method"):
    for metric in ["accuracy","macro_precision","macro_recall","macro_f1","ai_precision","ai_recall","ai_f1","roc_auc","average_precision"]:
        vals=g[metric]
        stability.append(dict(method=name,metric=metric,n_runs=len(vals),mean=vals.mean(),std=vals.std(ddof=1),min=vals.min(),max=vals.max(),range=vals.max()-vals.min()))
stability=pd.DataFrame(stability)
old=csv("week10/analysis/multi_seed_stability.csv")
joined=stability.merge(old,on=["method","metric"],validate="one_to_one",suffixes=("_new","_old"))
assert len(joined)==len(old)==len(stability)
for k in ["n_runs","mean","std","min","max","range"]: assert np.allclose(joined[k+"_new"],joined[k+"_old"],atol=1e-8)
save_table(stability,"week10_seed_stability.csv")
display(pd.crosstab([test.width,test.height],test.label))
assert accuracy_score(test.label,(test.width<1024).astype(int))==1
display(csv("week10/resource_benchmark/resource_benchmark_summary.csv"))
show_image("week10/analysis/final_confusion_matrices.png")
show_image("week10/analysis/multi_seed_macro_f1.png")
passed("Week 10 final evaluation","17 x 600 predictions; 3-seed statistics verified")
print('[10/16] Week 10 - final evaluation — DONE', flush=True)


# Original notebook position: 152

print('[11/16] Week 11 - dataset audit — START', flush=True)
ext=csv("week11/data_audit/external_manifest_v1.csv",dtype={"phash":str})
audit11=js("week11/data_audit/audit_summary.json")
assert digest(artifact("week11/data_audit/external_manifest_v1.csv"))==audit11["manifest_sha256"]
assert len(ext)==4000 and ext.candidate_id.is_unique and ext.sha256.is_unique
assert set(ext.sha256).isdisjoint(m.sha256)
assert pd.crosstab(ext.role,ext.label).reindex(["extra_train","external_dev","external_test"]).to_numpy().tolist()==[[1000,1000],[500,500],[500,500]]
ed=ext[ext.role=="external_dev"];et=ext[ext.role=="external_test"]
assert et.width.eq(256).all() and et.height.eq(256).all() and et.original_format.eq("JPEG").all()
display(pd.crosstab([ext.role,ext.source],ext.label))
display(csv("week11/data_audit/metadata_bias_audit.csv"))
p11=csv("week11/baseline_evaluation/baseline_predictions.csv")
r11=csv("week11/baseline_evaluation/baseline_metrics.csv")
save_table(audit_table(p11,r11,["method","condition"],"candidate_id",label_reference=ed),"week11_external_dev.csv")
passed("Week 11 data and frozen baselines","4000 locked images; 6000 development predictions")
print('[11/16] Week 11 - dataset audit — DONE', flush=True)


# Original notebook position: 154

print('[12/16] Week 11 - training comparisons — START', flush=True)
pi=csv("week11/improvement/experiment_predictions.csv").rename(columns={"role":"split"})
ri=csv("week11/improvement/experiment_metrics.csv")
fm=csv("week11/improvement/feature_manifest.csv")
vi=audit_table(pi,ri,["model_id","eval_condition","split"],"sample_id")
for _,g in pi.groupby(["model_id","eval_condition","split"]):
    labels_match(g,fm[fm.role==g.split.iloc[0]],"sample_id")
save_table(vi,"week11_classifier_experiments.csv")
fixed=csv("week11/selection/fixed_threshold_selection.csv")
for _,r in fixed.iterrows():
    row=vi[(vi.model_id==r.model_id)&(vi.eval_condition==r.condition)]
    f=float(row[row.split=="external_dev"].macro_f1.iloc[0])
    v=float(row[row.split=="original_validation"].macro_f1.iloc[0])
    base=vi[(vi.model_id=="locked_baseline")&(vi.eval_condition==r.condition)&(vi.split=="external_dev")].macro_f1.iloc[0]
    base_val=vi[(vi.model_id=="locked_baseline")&(vi.eval_condition=="original")&(vi.split=="original_validation")].macro_f1.iloc[0]
    assert np.isclose(f-base,r.external_dev_f1_gain) and np.isclose(base_val-v,r.original_validation_f1_drop)
    assert bool(r.all_criteria_pass)==bool(f-base>=.05 and base_val-v<=.05)
assert not fixed.all_criteria_pass.any()
display(fixed)
display(csv("week11/selection/best_calibrated_configs.csv"))
show_image("week11/figures/02_training_ablation_retention.png")
passed("Week 11 controlled training","28 records; neither fixed-threshold success criterion set fully met")
print('[12/16] Week 11 - training comparisons — DONE', flush=True)


# Original notebook position: 156

print('[13/16] Week 11 - external test — START', flush=True)
proto=js("week11/selection/final_external_protocol.json")
assert proto["status"]=="locked_before_wildfake_inference" and proto["manifest_sha256"]==audit11["manifest_sha256"]
assert not proto["fixed_threshold_success"] and not proto["exploratory_calibration_success"]
p=csv("week11/external_evaluation/wildfake_predictions.csv")
r=csv("week11/external_evaluation/wildfake_metrics.csv")
for run in proto["runs"]:
    row=r[r.run_id.eq(run["run_id"])].iloc[0]
    assert row.threshold==run["threshold"] and row.checkpoint_sha256==run["checkpoint_sha256"]
    if run["role"] in ("original_baseline","calibration_control"):
        path="week05/models/"+model_files[run["method"]]
    else:path="week11/improvement/models/multi_source_original.joblib"
    assert digest(artifact(path))==run["checkpoint_sha256"]
v11=audit_table(p,r,["run_id"],"candidate_id",label_reference=et)
save_table(v11,"week11_wildfake.csv")
display(csv("week11/external_evaluation/wildfake_by_source.csv"))
for name in ["01_cross_dataset_accuracy","03_wildfake_metrics","04_wildfake_confusion_matrices","05_wildfake_score_distributions","06_wildfake_error_examples"]:
    show_image(f"week11/figures/{name}.png")
passed("Week 11 independent evaluation","6 x 1000 predictions and protocol/checkpoint identities")
print('[13/16] Week 11 - external test — DONE', flush=True)


# Original notebook position: 170

print('[14/16] Week 12 - web smoke test — START', flush=True)
import importlib.util, threading, urllib.request, urllib.error
webdir=WORK/"web_demo"
webdir.mkdir(exist_ok=True)
for name in ["model.py","web.py","run_web.py","index.html","requirements.txt","final_config.json","final_model.pt","samples/anh_that.png","samples/anh_ai_deepfloyd.png"]:
    dest=webdir/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    source=artifact("web/"+name)
    if not dest.is_file() or digest(dest)!=digest(source): shutil.copyfile(source,dest)
assert digest(webdir/"final_model.pt")==cfg["checkpoint_sha256"]
if RUN_WEB_SMOKE:
    import torch
    import torchvision
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    # Run original API in a separate subprocess to avoid module name clashes.
    import subprocess, textwrap
    script = r"""
import json,sys,threading,urllib.request,urllib.error,uuid
from pathlib import Path
from run_web import load_frozen_scorer
import web
root=Path.cwd()
config,scorer=load_frozen_scorer()
historical=json.loads(Path(sys.argv[1]).read_text())
checks=[]
def get(url,data=None,headers=None):
    req=urllib.request.Request(url,data=data,headers=headers or {})
    try:
        with urllib.request.urlopen(req,timeout=60) as resp: return resp.status,resp.read()
    except urllib.error.HTTPError as e:return e.code,e.read()
def upload(url,raw):
    b=uuid.uuid4().hex
    body=(f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="sample.png"\r\nContent-Type: image/png\r\n\r\n').encode()+raw+f'\r\n--{b}--\r\n'.encode()
    return get(url,body,{"Content-Type":f"multipart/form-data; boundary={b}"})
with web.serve(scorer,port=0) as server:
    worker=threading.Thread(target=server.serve_forever,daemon=True)
    worker.start()
    try:
        base=f"http://127.0.0.1:{server.server_port}"
        for name,path in [("ui_served","/"),("health","/api/v1/health")]:
            status,_=get(base+path);assert status==200;checks.append(dict(case=name,status=status))
        endpoint=base+"/api/v1/predict"
        for label,filename in [(0,"anh_that.png"),(1,"anh_ai_deepfloyd.png")]:
            old=next(x for x in historical["checks"] if x["case"]=="sample_upload" and x["ground_truth"]==label)
            status,raw=upload(endpoint,(root/"samples"/filename).read_bytes())
            assert status==200,(status,raw)
            result=json.loads(raw)
            delta=abs(result["score_ai"]-old["notebook_score_ai"])
            assert delta<1e-4 and result["label"]==old["label"] and result["threshold"]==config["threshold"],(result,delta)
            checks.append(dict(case="sample_upload",filename=filename,status=status,score_ai=result["score_ai"],expected_score=old["notebook_score_ai"],difference=delta,label=result["label"]))
        for name,request,expected in [("missing_upload",lambda:get(endpoint,b""),400),("invalid_file",lambda:upload(endpoint,b"invalid image"),400),("oversize_upload",lambda:upload(endpoint,b"x"*(10*1024**2+1)),413)]:
            status,_=request();assert status==expected,(name,status);checks.append(dict(case=name,status=status))
    finally:
        server.shutdown();worker.join(timeout=10)
Path(sys.argv[2]).write_text(json.dumps({"checkpoint_sha256":config["checkpoint_sha256"],"threshold":config["threshold"],"checks":checks},indent=2))
"""
    test_script=webdir/"week12_smoke.py"
    test_script.write_text(script)
    log=OUT/"week12_web_smoke.json"
    subprocess.run([sys.executable,str(test_script),str(artifact("week09/web_final_smoke.json")),str(log)],cwd=webdir,check=True,timeout=180,env={**os.environ,"OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2"})
    display(pd.DataFrame(json.loads(log.read_text())["checks"]))
    passed("Live web inference/API","7 HTTP checks including 2 fresh predictions")
else:
    (OUT/"week12_web_smoke.json").unlink(missing_ok=True)
    CHECKS.append({"check":"Live web inference/API","status":"SKIPPED","detail":"RUN_WEB_SMOKE=False, metrics-only mode"})
    print("SKIPPED live inference. Historical web smoke:",js("week09/web_final_smoke.json")["checks"])
print('[14/16] Week 12 - web smoke test — DONE', flush=True)


# Original notebook position: 172

print('[15/16] Week 12 - cross-dataset summary — START', flush=True)
cross=[]
runids={"ResNet-18":"resnet18_locked_baseline","CLIP":"clip_locked_baseline","DINOv2":"dinov2_locked_baseline"}
external_ids={"ResNet-18":"baseline_resnet18","CLIP":"baseline_clip","DINOv2":"baseline_dinov2"}
for method in methods:
    a=float(v10.loc[v10.run_id.eq(runids[method]),"accuracy"].iloc[0])
    d=float(r11.loc[r11.method.eq(method)&r11.condition.eq("original"),"accuracy"].iloc[0])
    e=float(v11.loc[v11.run_id.eq(external_ids[method]),"accuracy"].iloc[0])
    cross.append({"method":method,"CommunityForensics (test)":a,"Tiny-GenImage (dev)":d,"WildFake (test)":e})
cross=pd.DataFrame(cross)
save_table(cross,"week12_cross_dataset_comparison.csv")
ax=cross.set_index("method").mul(100).plot(kind="bar",figsize=(9,4),rot=0)
ax.axhline(50,color="gray",ls="--",lw=1);ax.set_ylabel("Accuracy (%)");ax.set_ylim(0,110)
for bars in ax.containers:ax.bar_label(bars,fmt="%.1f",padding=2,fontsize=9)
ax.figure.tight_layout();ax.figure.savefig(OUT/"week12_cross_dataset.png",dpi=180);plt.show();plt.close(ax.figure)
print('[15/16] Week 12 - cross-dataset summary — DONE', flush=True)


# Original notebook position: 174

print('[16/16] Week 12 - export — START', flush=True)
roles=[
("Đặng Châu Minh","Coordination, scope, report integration"),
("Vũ Thành An","Dataset selection, cleaning, split and leakage audit"),
("Nguyễn Tiến Dũng","CNN method, training and deployment support"),
("Nguyễn Thị Lương","CLIP method and experiments"),
("Trần Đức Minh","DINOv2 and improvement design"),
("Phạm Tuấn Tùng Lâm","Evaluation, ablations and error analysis"),
("Nguyễn Duy Nam","Web interface, integration and testing")]
contributions=pd.DataFrame(roles,columns=["member","planned_responsibility"])
contributions["actual_contribution_confirmation"]="Pending member confirmation"
save_table(contributions,"week12_contribution_draft.csv")
registry=js("week11/dataset_setup.json")
display(pd.DataFrame(registry["datasets"]).T)
summary={
"mode":"reproduce_archived_metrics_and_demo" if RUN_WEB_SMOKE else "metrics_only",
"input_integrity":"required_inputs_verified",
"evidence_exact_hash_count":len(RESOLVED)-len(CONTENT_VERIFIED),
"historical_content_verified":CONTENT_VERIFIED,
"optional_historical_unverified":OPTIONAL_UNVERIFIED,
"checks":CHECKS,
"all_executed_checks_passed":all(c["status"]=="PASS" for c in CHECKS if c["status"]!="SKIPPED"),
"full_retraining_performed":False,"full_test_image_inference_performed":False,
"live_demo_inference_performed":RUN_WEB_SMOKE,
"frozen_checkpoint_sha256":cfg["checkpoint_sha256"],
"improvement_success":False,
"remaining_human_deliverables":["final report and verified bibliography","slide deck","video demo","member-confirmed contribution table","presentation rehearsal"],
"runtime":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__}}
(OUT/"week12_verification.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False))
archive=WORK/"week12_verified_outputs.zip"
with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.iterdir()):
        if f.is_file(): z.write(f,f.name)
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
display(pd.DataFrame(CHECKS))
print("Week 12 verification:",archive)
display(FileLink(str(archive.relative_to(Path.cwd())) if archive.is_relative_to(Path.cwd()) else str(archive)))
print('[16/16] Week 12 - export — DONE', flush=True)
