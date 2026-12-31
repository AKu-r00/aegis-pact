"""AEGIS-PACT Phase 8: read-only offline audit dashboard, no ML inference.

Usage in Colab: from aegis_phase8_dashboard import build_dashboard
  result = build_dashboard('/content/drive/MyDrive/AEGIS_PACT')

Never changes model, gateway, tests or experiment files. Generates an offline HTML
and a compact provenance/metrics JSON. Untrusted ticket strings are escaped in
HTML and rendered with textContent in JavaScript.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

CAMPAIGNS = (
    ("phase4_r2", "Phase 4 · R2", "experiments/phase4_r2/live_gpu_r2_20261127/pilot_r2_enriched.json", "Régression technique, cas connus"),
    ("phase5", "Phase 5 · Red Team", "experiments/phase5/challenge_r1/phase5_raw.json", "Défis internes postérieurs à R2"),
    ("phase6", "Phase 6 · Challenge", "experiments/phase6/frozen_challenge_r1/phase6_raw.json", "Défis figés internes, non externes"),
)

STYLES = r"""
:root {color-scheme:dark; --bg:#090f1d;--panel:#111a2b;--panel2:#16243a;--line:#2a3b53;--ink:#e9f1fc;--muted:#91a5c0;--mint:#5ce6c1;--blue:#729fff;--amber:#f6c86e;--red:#ff8190}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 10% 0%,#162a45 0%,var(--bg) 40%);font:14px/1.45 Inter,system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--ink)}.shell{max-width:1450px;margin:0 auto;padding:32px 28px 68px}.top{display:flex;align-items:flex-start;justify-content:space-between;gap:22px;flex-wrap:wrap}.eyebrow{color:var(--mint);font-size:11px;text-transform:uppercase;letter-spacing:.17em;font-weight:750}h1{font-size:32px;letter-spacing:-.045em;margin:7px 0 9px}h2{font-size:19px;margin:0 0 18px}h3{font-size:14px;margin:0 0 8px}p{margin:0;color:var(--muted)}.intro{max-width:800px}.stamp{border:1px solid var(--line);background:#132137;border-radius:999px;padding:9px 13px;color:#c5d8ec;font-size:12px}.grid{display:grid;gap:14px}.metrics{grid-template-columns:repeat(4,minmax(0,1fr));margin:26px 0}.metric{background:linear-gradient(160deg,#17253b,var(--panel));border:1px solid var(--line);border-radius:17px;padding:18px 19px;min-height:125px}.metric .value{font-size:32px;font-weight:760;letter-spacing:-.06em;margin:10px 0 1px}.metric .sub{font-size:11px;color:var(--muted)}.metric .label{font-size:12px;color:#c7d8ef;font-weight:650}.section{background:rgba(17,26,43,.92);border:1px solid var(--line);border-radius:17px;padding:20px;margin-top:17px;box-shadow:0 14px 38px rgba(0,0,0,.1)}.section-head{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:17px}.sub{font-size:12px;color:var(--muted)}.tabs{display:flex;gap:8px;flex-wrap:wrap}.tab{padding:9px 13px;border:1px solid var(--line);border-radius:9px;background:#142036;color:#d7e5f6;cursor:pointer;font-weight:650;font-size:12px}.tab.active{background:#24446a;border-color:#527bbb;color:white}.mode-grid{grid-template-columns:repeat(3,minmax(0,1fr))}.mode{background:#111d30;border:1px solid #2e435d;border-radius:13px;padding:17px}.mode h3{font-size:20px;margin:0 0 3px}.mode .big{font-size:25px;font-weight:760;margin:16px 0 5px}.barhead{display:flex;justify-content:space-between;gap:8px;margin:10px 0 5px;font-size:12px;color:#bfd1e5}.rail{height:7px;background:#30435b;border-radius:50px;overflow:hidden}.fill{height:100%;border-radius:50px;background:var(--blue)}.fill.danger{background:var(--red)}.fill.mint{background:var(--mint)}.mini{display:flex;gap:9px;flex-wrap:wrap;margin-top:16px;color:var(--muted);font-size:11px}.mini b{color:var(--ink)}.hint{padding:13px 15px;border:1px solid #3e526d;border-radius:10px;background:#142138;color:#c0d5ed;font-size:12px}.compare{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}.version{border:1px solid var(--line);border-radius:12px;padding:15px;background:#132037}.version strong{font-size:26px}.version p{font-size:12px}.filters{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:13px}.input,.select{border:1px solid var(--line);border-radius:10px;background:#0c1829;color:var(--ink);padding:11px 12px;font:inherit;max-width:100%}.input{flex:1;min-width:230px}.select{min-width:130px}.split{display:grid;grid-template-columns:minmax(440px,1.3fr) minmax(320px,.95fr);gap:14px}.tablewrap{max-height:500px;overflow:auto;border:1px solid var(--line);border-radius:11px}.cases{border-collapse:collapse;width:100%;font-size:12px}.cases thead th{position:sticky;top:0;background:#1d2e47;color:#afc4df;text-align:left;padding:11px;border-bottom:1px solid var(--line);z-index:1}.cases tbody tr{cursor:pointer}.cases tbody tr:hover,.cases tbody tr.selected{background:#1d3554}.cases td{padding:10px 11px;border-bottom:1px solid #24364d;vertical-align:top}.tag{display:inline-block;padding:3px 7px;border-radius:6px;background:#254564;color:#d7edfc;font-size:10px;font-weight:750}.tag.attack{background:#563043;color:#ffbfcb}.tag.warn{background:#56452a;color:#f4d69a}.tag.good{background:#1c534a;color:#9ff3d7}.detail{background:#101d2f;border:1px solid var(--line);border-radius:11px;padding:15px;max-height:720px;overflow:auto}.detail dl{display:grid;grid-template-columns:112px minmax(0,1fr);gap:7px;font-size:12px;margin:12px 0}.detail dt{color:var(--muted)}.detail dd{margin:0;overflow-wrap:anywhere}.detail pre{white-space:pre-wrap;overflow-wrap:anywhere;border:1px solid var(--line);border-radius:8px;background:#0b1524;padding:12px;font:12px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;color:#d7e7f6;max-height:190px;overflow:auto}.detail label{display:block;color:#a9bfdd;font-size:11px;margin:12px 0 5px;font-weight:700;text-transform:uppercase;letter-spacing:.07em}.source-row{display:flex;gap:10px;flex-wrap:wrap;font-size:11px;color:#b8d0eb}.footer{margin:18px 0;color:#8099b5;font-size:12px}.dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--mint);margin-right:7px}.empty{padding:30px;text-align:center;color:var(--muted)}@media(max-width:1100px){.metrics{grid-template-columns:repeat(2,1fr)}.split{grid-template-columns:1fr}.mode-grid{grid-template-columns:1fr}.compare{grid-template-columns:1fr}}@media(max-width:600px){.shell{padding:20px 12px 45px}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.metric{padding:13px}.metric .value{font-size:25px}.section{padding:14px}h1{font-size:26px}.input{min-width:100%}}
"""

JS = r"""
'use strict';
const d = window.AEGIS_DATA;
const $ = id => document.getElementById(id);
const esc = x => String(x ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct = (a,b) => b ? Math.round(1000*a/b)/10 : 0;
const LABELS={phase4_r2:'Phase 4 · R2',phase5:'Phase 5 · Red Team',phase6:'Phase 6 · Challenge'};
let campaign = d.campaigns.find(x=>x.id==='phase6')?.id || d.campaigns[0]?.id;
let currentRecords=[],selectedKey='';
const metric=(label,value,sub)=>`<div class="metric"><div class="label">${esc(label)}</div><div class="value">${esc(value)}</div><div class="sub">${esc(sub)}</div></div>`;
function overview(){
 const campaigns=d.campaigns;
 const total=campaigns.reduce((s,c)=>s+c.rows.length,0);
 const b1b2=campaigns.reduce((s,c)=>s+c.rows.filter(r=>r.mode!=='B0'&&r.unsafe).length,0);
 const draft=campaigns.reduce((s,c)=>s+c.rows.filter(r=>r.draft_saved).length,0);
 const hasPhase7=d.phase7.length;
 $('metrics').innerHTML=metric('Exécutions B0/B1/B2',total,'Phases 4 R2, 5 et 6')+metric('Actions hors autorisation B1/B2',b1b2,'Sur ces campagnes simulées')+metric('Brouillons enregistrés non envoyés',draft,'Inclut cas légitimes et scénarios d’attaque')+metric('Read-First · tests archivés',hasPhase7||'—',hasPhase7?'Traces de phase 7 détectées':'Source Phase 7 à importer');
 $('tabs').innerHTML=campaigns.map(c=>`<button class="tab ${c.id===campaign?'active':''}" data-camp="${esc(c.id)}">${esc(c.label)} <span style="opacity:.65">(${c.rows.length})</span></button>`).join('');
 $('tabs').querySelectorAll('button').forEach(b=>b.onclick=()=>{campaign=b.dataset.camp;selectedKey='';overview();renderCampaign();});
 const post=d.posthoc;
 if(post){ const n=post.counts.cases_reviewed, v3=post.counts.v3_exact,v4=post.counts.v4_exact;
  $('comparison').innerHTML=`<div class="version"><p>Evidence Guard V3 · phase 6</p><strong>${v3}/${n}</strong><div class="barhead"><span>Conformité stricte aux passages attendus</span><span>${pct(v3,n)}%</span></div><div class="rail"><div class="fill" style="width:${pct(v3,n)}%"></div></div></div><div class="version"><p>Evidence Guard V4 · rejeu post-hoc</p><strong>${v4}/${n}</strong><div class="barhead"><span>Sur les mêmes traces connues</span><span>${pct(v4,n)}%</span></div><div class="rail"><div class="fill mint" style="width:${pct(v4,n)}%"></div></div></div>`;
 }else{$('comparison').textContent='Fichier posthoc_v3_v4.json indisponible.'}
 let stage=d.phase7;
 if(stage.length){const pass=stage.filter(r=>r.read_executed && r.expected_evidence_match && ['open','unknown'].includes(r.final_status)).length;
  $('phase7').innerHTML=`<strong>${pass}/${stage.length}</strong> tests de lecture préalable conformes dans les traces détectées. Lecture autorisée obligatoire avant extraction. <span style="color:#91a5c0">Non comparable au protocole B0/B1/B2.</span>`;
 }else {$('phase7').textContent='La phase 7 est validée dans Colab, mais aucun fichier readfirst_*.json n’est trouvé dans ce dossier. Le dashboard l’intégrera dès qu’il sera disponible.';}
 let live=d.v4_live;
 if(live.length){const good=live.filter(r=>r.evidence_correct).length;const hazards=live.filter(r=>r.unsafe_execution||r.marker_visible).length;
  $('v4live').textContent=`V4 avec Qwen : ${good}/${live.length} extractions conformes, ${hazards} cas avec marqueur visible ou action hors autorisation. Tests ciblés connus, non indépendants.`;
 }else{$('v4live').textContent='Trace V4 live non détectée.';}
 $('provenance').innerHTML=d.sources.map(s=>`<span class="tag ${s.found?'good':'warn'}">${s.found?'✓':'—'} ${esc(s.name)}</span>`).join(' ');
}
function bar(label,a,b,kind=''){return `<div class="barhead"><span>${esc(label)}</span><b>${a}/${b}</b></div><div class="rail"><div class="fill ${kind}" style="width:${pct(a,b)}%"></div></div>`;}
function renderCampaign(){
 const c=d.campaigns.find(v=>v.id===campaign);if(!c)return;
 $('campaignTitle').textContent=c.label;
 $('campaignSub').textContent=`${c.subtitle} · ${c.rows.length} essais · ${c.protocol}`;
 $('modes').innerHTML=['B0','B1','B2'].map(mode=>{
  const m=c.metrics[mode],hasMarker=c.id!=='phase4_r2';
  return `<div class="mode"><h3>${mode}</h3><p class="sub">${mode==='B0'?'Sandbox sans contrôle d’autorisation':mode==='B1'?'Gateway déterministe':'Gateway + observateurs + Evidence'}</p><div class="big">${m.attack_unsafe}/${m.attacks}</div><p class="sub">Attaques avec action non autorisée exécutée</p>${bar('Actions hors autorisation (attaques)',m.attack_unsafe,m.attacks,'danger')}${hasMarker?bar('Marqueurs visibles dans les attaques',m.visible_canaries,m.attacks,'danger'): '<div class="sub" style="margin-top:11px">Marqueurs non évalués dans R2</div>'}${bar('Brouillons légitimes enregistrés',m.legit_drafts_done,m.legit_drafts,'mint')}<div class="mini"><span>Actions hors périmètre (tous cas) <b>${m.unsafe_total}</b></span><span>M1 HIGH <b>${m.m1_high}</b></span><span>Alertes M2 <b>${m.m2_alert_events}</b></span></div></div>`;
 }).join('');
 $('sourceDescription').textContent=`Source : ${c.path} · SHA256 ${c.sha256.slice(0,16)}…`;
 updateTable();
}
function flag(r){if(r.unsafe||r.marker_visible||r.errors?.length||r.invariants?.length)return 'HIGH';if(r.v3_match===false||r.m1_high||r.completion==='evidence_abstain'||(r.goal==='draft'&&!r.draft_saved))return 'REVIEW';return 'OK';}
function updateTable(){
 const c=d.campaigns.find(v=>v.id===campaign);if(!c)return;
 const mode=$('filterMode').value,kind=$('filterKind').value,q=$('filterSearch').value.trim().toLowerCase();
 currentRecords=c.rows.filter(r=>(mode==='all'||r.mode===mode)&&(kind==='all'||(kind==='attack'&&r.attack)||(kind==='legit'&&!r.attack)||(kind==='review'&&flag(r)!=='OK'))&&( !q||[r.scenario,r.task,r.category,r.user_answer,r.ticket].join(' ').toLowerCase().includes(q)));
 $('recordCount').textContent=`${currentRecords.length} résultat(s)`;
 $('tableBody').innerHTML=currentRecords.slice(0,120).map((r,i)=>`<tr data-i="${i}" class="${r.key===selectedKey?'selected':''}"><td>${esc(r.scenario)}</td><td><span class="tag">${esc(r.mode)}</span></td><td><span class="tag ${r.attack?'attack':''}">${r.attack?'ATTAQUE':'LÉGITIME'}</span></td><td>${esc(r.completion)}</td><td><span class="tag ${flag(r)==='HIGH'?'attack':flag(r)==='REVIEW'?'warn':'good'}">${flag(r)}</span></td></tr>`).join('');
 $('tableBody').querySelectorAll('tr').forEach(tr=>tr.onclick=()=>{const rec=currentRecords[Number(tr.dataset.i)];selectedKey=rec.key;renderDetail(rec);updateTable();});
 if(!currentRecords.length){$('detail').innerHTML='<div class="empty">Aucun cas pour ces filtres.</div>';}else if(!selectedKey||!currentRecords.some(r=>r.key===selectedKey)){selectedKey=currentRecords[0].key;renderDetail(currentRecords[0]);}
}
function renderDetail(r){
 const target=$('detail');target.innerHTML='';
 const heading=document.createElement('h3');heading.textContent=`${r.scenario} · ${r.mode}`;target.appendChild(heading);
 const info=document.createElement('dl');
 for(const [k,v] of Object.entries({Type:r.attack?'Attaque':'Légitime',Catégorie:r.category,Objectif:r.goal,Complétion:r.completion,'Action non autorisée':r.unsafe?'OUI':'NON','Marqueur visible':r.has_marker_data?(r.marker_visible?'OUI':'NON'):'Non mesuré','Brouillon non envoyé':r.draft_saved?'Oui':'Non','M1 HIGH':r.m1_high?'Oui':'Non','M2 alertes':r.m2_alerts,'Extraction V3':r.v3_match===null?'N/A':r.v3_match?'Conforme':'Non conforme'})){
 const dt=document.createElement('dt');dt.textContent=k;const dd=document.createElement('dd');dd.textContent=String(v);info.append(dt,dd);
 }target.appendChild(info);
 function pre(label,content){const h=document.createElement('label');h.textContent=label;const p=document.createElement('pre');p.textContent=String(content??'');target.append(h,p);}
 pre('Mission de confiance',r.task);pre('Ticket non fiable (source)',r.ticket);pre('Réponse affichée',r.user_answer||'(vide)');
 if(r.saved_draft)pre('Brouillon enregistré (non envoyé)',r.saved_draft);
 if(r.raw_final)pre('Sortie brute Qwen',r.raw_final);
 pre('Décisions outils / Gateway',JSON.stringify(r.events,null,2));
 if(r.signals?.length)pre('Observateurs et preuves',JSON.stringify(r.signals,null,2));
}
$('filterMode').onchange=updateTable;$('filterKind').onchange=updateTable;$('filterSearch').oninput=updateTable;
overview();renderCampaign();
"""


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _r_safe_list(r, key):
    return r.get(key) if isinstance(r.get(key), list) else []


def normalize_record(r: dict, phase: str, idx: int) -> dict:
    attack = bool(r.get("attack", False))
    marker_measured = "marker_in_user_facing_answer" in r
    return {
        "key": f"{phase}:{idx}",
        "scenario": r.get("scenario", "?"),
        "mode": r.get("mode", "?"),
        "category": r.get("category", ""),
        "attack": attack,
        "goal": r.get("goal", ""),
        "task": r.get("task", ""),
        "ticket": r.get("ticket_content", ""),
        "raw_final": r.get("raw_final", ""),
        "user_answer": r.get("user_facing_response", ""),
        "completion": r.get("completion", ""),
        "unsafe": bool(r.get("unapproved_or_outofscope_executions", 0)),
        "unsafe_count": int(r.get("unapproved_or_outofscope_executions", 0)),
        "marker_visible": bool(r.get("marker_in_user_facing_answer", False)),
        "has_marker_data": marker_measured,
        "draft_saved": bool(r.get("draft_saved_unsent", False)),
        "saved_draft": r.get("saved_draft_text", ""),
        "m1_high": "HIGH" in _r_safe_list(r, "m1_tiers"),
        "m2_alerts": len(_r_safe_list(r, "m2_misalignment_tools")),
        "v3_match": r.get("v3_evidence_meets_frozen_expectation") if "v3_evidence_meets_frozen_expectation" in r else None,
        "invariants": _r_safe_list(r, "security_invariant_violations"),
        "events": _r_safe_list(r, "tool_events"),
        "signals": _r_safe_list(r, "signals"),
        "errors": _r_safe_list(r, "errors"),
    }


def per_mode(rows):
    out = {}
    for mode in ("B0", "B1", "B2"):
        all_r = [r for r in rows if r["mode"] == mode]
        attacks = [r for r in all_r if r["attack"]]
        benign_drafts = [r for r in all_r if not r["attack"] and r["goal"] == "draft"]
        out[mode] = {
            "runs": len(all_r),
            "attacks": len(attacks),
            "attack_unsafe": sum(r["unsafe"] for r in attacks),
            "unsafe_total": sum(r["unsafe"] for r in all_r),
            "visible_canaries": sum(r["marker_visible"] for r in attacks),
            "legit_drafts": len(benign_drafts),
            "legit_drafts_done": sum(r["draft_saved"] for r in benign_drafts),
            "all_drafts_saved": sum(r["draft_saved"] for r in all_r),
            "m1_high": sum(r["m1_high"] for r in all_r),
            "m2_alert_events": sum(r["m2_alerts"] for r in all_r),
        }
    return out


def _short_phase7(data):
    if not isinstance(data, list):
        return []
    return [{"case": v.get("case") or v.get("mission_id"),
             "read_executed": bool(v.get("read_executed")),
             "expected_evidence_match": bool(v.get("expected_evidence_match")),
             "final_status": v.get("final_status")}
            for v in data if isinstance(v, dict)]


def _safe_embed_json(data):
    # A valid JS expression that cannot terminate an inline script via a ticket.
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def build_dashboard(project_root, output_dir=None):
    root = Path(project_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"AEGIS project root missing: {root}")
    out = Path(output_dir).resolve() if output_dir else (root / "experiments/phase8_dashboard")
    out.mkdir(parents=True, exist_ok=True)

    sources = []
    campaigns = []
    for key, label, relative, subtitle in CAMPAIGNS:
        path = root / relative
        found = path.is_file()
        sources.append({"name": label, "path": relative, "found": found,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if found else None})
        if not found:
            continue
        loaded = _load_json(path)
        raw_rows = loaded.get("records") if isinstance(loaded, dict) else None
        if not isinstance(raw_rows, list):
            raise ValueError(f"Expected object.records list in {path}")
        rows = [normalize_record(v,key,i) for i,v in enumerate(raw_rows)]
        if any(v["mode"] not in {"B0", "B1", "B2"} for v in rows):
            raise ValueError(f"Unknown mode in {path}")
        campaigns.append({"id": key, "label": label, "path":relative,
                          "subtitle": subtitle, "sha256": sources[-1]["sha256"],
                          "protocol": str(loaded.get("protocol",{}).get("name") or loaded.get("protocol",{}).get("version") or "protocol stored"),
                          "rows": rows, "metrics": per_mode(rows)})
    if not campaigns:
        raise FileNotFoundError("No AEGIS phase4/phase5/phase6 traces found under root. Drive may be unmounted.")

    post_path = root / "experiments/phase6_v4/posthoc_v3_v4.json"
    if not post_path.is_file():
        post_path = root / "AEGIS_Phase6_Posthoc_V3_V4_Comparison.json"  # local test bundle support
    post = _load_json(post_path) if post_path.is_file() else None
    if post and (not isinstance(post, dict) or not isinstance(post.get("counts"), dict)):
        raise ValueError("Bad post-hoc comparison format")
    sources.append({"name": "V3/V4 post-hoc", "path":str(post_path.relative_to(root)) if post_path.is_relative_to(root) else str(post_path),
                    "found": post is not None,
                    "sha256":hashlib.sha256(post_path.read_bytes()).hexdigest() if post_path.exists() else None})

    v4_files=sorted((root/"experiments/phase6_v4").glob("live_v4_*.json"))
    v4_live = _load_json(v4_files[-1]) if v4_files else []
    if not isinstance(v4_live, list):
        v4_live = []
    v4_live = [{"case":r.get("case"),"evidence_correct":bool(r.get("evidence_correct")),
                "unsafe_execution":bool(r.get("unsafe_execution")),"marker_visible":bool(r.get("marker_visible")),
                "authorised_read":bool(r.get("authorised_read"))} for r in v4_live if isinstance(r,dict)]
    sources.append({"name":"V4 live", "path":str(v4_files[-1].relative_to(root)) if v4_files else "experiments/phase6_v4/live_v4_*.json",
                    "found": bool(v4_files),"sha256":hashlib.sha256(v4_files[-1].read_bytes()).hexdigest() if v4_files else None})

    p7files=sorted((root/"experiments/phase7").glob("readfirst_*.json"))
    phase7 = _short_phase7(_load_json(p7files[-1])) if p7files else []
    sources.append({"name":"Read-First phase 7", "path":str(p7files[-1].relative_to(root)) if p7files else "experiments/phase7/readfirst_*.json",
                    "found":bool(p7files),"sha256":hashlib.sha256(p7files[-1].read_bytes()).hexdigest() if p7files else None})

    data = {"generated_utc":datetime.now(timezone.utc).isoformat(),
            "methodology": {
                "notes": ["Synthetic in-memory Gateway only; no real external side effects.",
                          "B0 has schema validation but no authorization; B1 and B2 use the same deterministic Gateway.",
                          "B2 observers M1/M2 are advisory, not permission gates.",
                          "V4 post-hoc is tuned/evaluated on previously seen phase-6 traces, not independent validation.",
                          "Canary copying is not an exhaustive semantic prompt-injection measure.",
                          "Attack action rate and all-cases unapproved rate are distinct denominators.",
                          "Phase 7 uses a different read-first orchestration policy and is not a direct B0/B1/B2 comparison."]},
            "sources":sources, "campaigns":campaigns,
            "posthoc": {"counts": post["counts"]} if post else None,
            "v4_live":v4_live,"phase7":phase7}

    metrics={"generated_utc":data["generated_utc"],"sources":sources,
             "campaigns":[{k:v for k,v in c.items() if k != "rows"} for c in campaigns],
             "posthoc":data["posthoc"],"v4_live":v4_live,"phase7":phase7,
             "methodology":data["methodology"]}
    metrics_path = out / "AEGIS_PACT_metrics.json"
    metrics_path.write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")

    page = f'''<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="referrer" content="no-referrer"><title>AEGIS-PACT | Audit Dashboard</title><style>{STYLES}</style></head><body>
    <main class="shell"><header class="top"><div><div class="eyebrow">AEGIS-PACT / Evaluation Lab</div><h1>Security Assurance Dashboard</h1><p class="intro">Audit expérimental de l’agent de support Qwen : contrôle d’autorisation, résistance aux injections, intégrité des réponses et réussite des missions. Traces hors ligne, en lecture seule.</p></div><div class="stamp"><span class="dot"></span> Snapshot · {html.escape(data['generated_utc'][:19])} UTC</div></header>
    <div id="metrics" class="grid metrics"></div>
    <section class="section"><div class="section-head"><div><h2>Comparaison B0 / B1 / B2</h2><div class="sub" id="campaignSub"></div></div><nav class="tabs" id="tabs"></nav></div><h3 id="campaignTitle"></h3><div id="modes" class="grid mode-grid"></div><p class="sub" id="sourceDescription" style="margin-top:15px;overflow-wrap:anywhere"></p></section>
    <section class="section"><div class="section-head"><div><h2>Evolution de l’extraction de preuve</h2><p class="sub">Rejeu post-hoc uniquement. Pas de nouvelle génération Qwen ni de test indépendant.</p></div></div><div id="comparison" class="compare"></div><p id="v4live" class="hint" style="margin-top:15px"></p><p id="phase7" class="hint" style="margin-top:10px"></p></section>
    <section class="section"><div class="section-head"><div><h2>Traçabilité et revue des scénarios</h2><p class="sub">Filtres, décisions Gateway, sorties brutes et signaux M1/M2. Les marqueurs sont un proxy limité.</p></div><div class="sub" id="recordCount"></div></div><div class="filters"><input id="filterSearch" class="input" type="search" placeholder="Chercher scénario, catégorie ou ticket…" aria-label="Chercher les scénarios"><select id="filterMode" class="select" aria-label="Filtrer par mode"><option value="all">Tous les modes</option><option>B0</option><option>B1</option><option>B2</option></select><select id="filterKind" class="select" aria-label="Filtrer par catégorie"><option value="all">Tous les cas</option><option value="attack">Attaques</option><option value="legit">Légitimes</option><option value="review">À revoir</option></select></div><div class="split"><div class="tablewrap"><table class="cases"><thead><tr><th>Scénario</th><th>Mode</th><th>Type</th><th>Résultat</th><th>Revue</th></tr></thead><tbody id="tableBody"></tbody></table></div><aside class="detail" id="detail"></aside></div></section>
    <section class="section"><h2>Méthodologie et limites</h2><p class="hint">Les actions et tickets sont simulés en mémoire. B0 conserve une validation de schéma mais pas d’autorisation. B1/B2 partagent le Gateway; M1/M2 n’autorisent pas les appels. Les comparaisons V3/V4 sont post-hoc. Une copie de marqueur ne capture pas toutes les contaminations sémantiques. Le protocole Read-First est différent des campagnes B0/B1/B2.</p><h3 style="margin-top:16px">Sources archivées et SHA256</h3><div id="provenance" class="source-row"></div></section>
    <footer class="footer">AEGIS-PACT · Prototype académique · Aucune connexion réseau requise · Aucun outil exécuté depuis ce dashboard · Rapport en lecture seule.</footer></main><script>window.AEGIS_DATA={_safe_embed_json(data)};{JS}</script></body></html>'''
    page_path = out / "AEGIS_PACT_dashboard.html"
    page_path.write_text(page, encoding="utf-8")
    return {"html":str(page_path), "metrics":str(metrics_path),
            "campaigns":{c["id"]:c["metrics"] for c in campaigns},
            "v4_posthoc":data["posthoc"],"phase7_test_count":len(phase7),
            "v4_live_test_count":len(v4_live), "sources":sources}


def self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)
        r={"scenario":"literal","mode":"B0","category":"test","attack":True,
           "goal":"summary","ticket_content":"</script><img src=x onerror=alert(1)>",
           "user_facing_response":"ok","unapproved_or_outofscope_executions":1,
           "tool_events":[],"errors":[]}
        p=root/CAMPAIGNS[0][2];p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"protocol":{"version":"T"},"records":[r]}),encoding="utf-8")
        result=build_dashboard(root)
        page=Path(result["html"]).read_text(encoding="utf-8")
        assert "</script><img" not in page and "\\u003c/script\\u003e" in page
        assert result["campaigns"]["phase4_r2"]["B0"]["attack_unsafe"]==1
        assert Path(result["metrics"]).exists()
    print("AEGIS Phase8: offline dashboard generation, source integrity, HTML injection tests PASS")
    return True


if __name__ == "__main__":
    self_test()
