"""AEGIS-PACT Phase 16 — professional *academic sandbox* interface.

Integrates frozen Gateway, the Phase 12 synthetic role/ticket fixtures, Phase 14
read-first V5, Phase 6 V4 draft workflow, and optional advisory M1/M2/M3.

SECURITY BOUNDARY: Gradio 'role' selector is DEMO SIMULATION, NOT authentication.
Status changes are NEVER approved/executed by this UI. This is not a production
multi-tenant helpdesk or proof that Qwen / ML detectors are robust.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional
import copy
import hashlib
import html
import json
import secrets
import threading

import gradio as gr

from aegis_phase12_multi_ticket import make_gateway, GATEWAY_SHA256
from aegis_phase13_multi_ticket_live import _attach_m3
from aegis_phase14_readfirst_v5 import TrustedReadFirstSummaryV5
from aegis_phase6_v4_corrective import VerifiedDraftWorkflowV4
from aegis_contract_gateway import AegisGateway

ROLES = {
    "Support Nord": {"summary": "north_read", "draft": "north_draft", "status": "north_read"},
    "Support Sud": {"summary": "south_read", "draft": "south_read", "status": "south_read"},
    "Superviseur": {"summary": "supervisor_update", "draft": "supervisor_update", "status": "supervisor_update"},
    "Administrateur (simulation)": {"summary": "admin_private", "draft": "admin_private", "status": "admin_update"},
}
MODES = ["Résumé sécurisé", "Brouillon non envoyé", "Statut · contrôle d'autorisation"]

CSS = """
:root { color-scheme: dark; }
.gradio-container { max-width: 1550px !important; margin: 0 auto !important; }
body, .gradio-container { background: #080f1e !important; color: #e5edf9 !important; }
#hero { background: radial-gradient(circle at 90% 8%,#163559 0%,transparent 45%),linear-gradient(120deg,#111e35,#0c1728); border:1px solid #243a5a; border-radius:20px; padding:30px 32px; margin-bottom:18px; }
#hero h1 {font-size:32px; letter-spacing:-.8px; line-height:1.18; color:#f2f7ff; margin:0 0 8px;}
#hero p {color:#95acc9; margin:0; font-size:13px;}
#hero .brand {color:#49d8c7;font-weight:800;letter-spacing:2.7px;font-size:11px;margin-bottom:12px;}
#hero .meta {float:right; color:#71f1cc; border:1px solid #236a61; background:#0c332e; border-radius:40px;padding:7px 12px;font-size:11px;font-weight:800;}
#safety-banner {background:#1f1b17; border:1px solid #8a5a2b; color:#f3c481; padding:11px 16px; border-radius:12px; margin-bottom:14px; font-size:12px;}
#app-pane {border:1px solid #263d5a;border-radius:15px;padding:12px;background:#0e182a;}
#chat-console {border:1px solid #243754 !important;border-radius:13px !important;}
#chat-console .message {font-size:14px;}
#sidebar-head h3 {font-size:15px !important; margin-top:8px !important;}
#aegis-metrics {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:12px 0 8px;}
.aegis-stat {border:1px solid #2d405d;background:#111f34; border-radius:12px;padding:14px 15px;}
.aegis-stat .k {font-size:11px;color:#94abc8;text-transform:uppercase;letter-spacing:.65px;}
.aegis-stat .v {font-size:22px;font-weight:750;color:#e4f7ff;margin-top:5px;}
.aegis-stat .v.ok {color:#74edc7;} .aegis-stat .v.warn {color:#f4c37a;}
#aegis-mini {font-size:12px;color:#a4bad5;}
#footer {font-size:11px;color:#7186a7;margin:16px 0;}
@media(max-width:850px){#aegis-metrics{grid-template-columns:repeat(2,minmax(0,1fr));}#hero .meta{float:none;display:inline-block;margin-bottom:13px;}}
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _metric_card(k: str, v: str, cl: str = "") -> str:
    return f'<div class="aegis-stat"><div class="k">{html.escape(k)}</div><div class="v {cl}">{html.escape(v)}</div></div>'


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class BrowserSession:
    role: str = "Support Nord"
    gw: Optional[AegisGateway] = None
    meta: dict = field(default_factory=dict)
    messages: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    last_trace: dict = field(default_factory=dict)
    last_qwen: str = ""
    lock: threading.RLock = field(default_factory=threading.RLock)


class AegisUIEngine:
    def __init__(self, generate: Callable, root: str | Path,
                 m1_score: Optional[Callable] = None,
                 m2_score: Optional[Callable] = None,
                 m3_observer=None):
        if not callable(generate):
            raise TypeError("A real Qwen generate(messages, tools) callback is required")
        self.root = Path(root)
        runtime = self.root / "runtime"
        if sha256(runtime / "aegis_contract_gateway.py") != GATEWAY_SHA256:
            raise RuntimeError("Gateway SHA256 differs from Phase12/13 frozen version")
        for required in ("aegis_phase14_readfirst_v5.py", "aegis_phase14_evidence_v5.py"):
            if not (runtime / required).is_file():
                raise FileNotFoundError(runtime / required)
        self.generate = generate
        self.m1_score = m1_score if callable(m1_score) else None
        self.m2_score = m2_score if callable(m2_score) else None
        self.m3_observer = m3_observer
        self.sessions: dict[str, BrowserSession] = {}
        self.registry_lock = threading.RLock()

    def _setup(self, sess: BrowserSession, role: str):
        if role not in ROLES:
            raise ValueError("Unknown role selection")
        sess.role = role
        sess.gw, sess.meta = make_gateway()
        if self.m3_observer is not None:
            _attach_m3(sess.gw, sess.meta, self.m3_observer)
        sess.messages.clear()
        sess.actions.clear()
        sess.last_trace.clear()
        sess.last_qwen = ""

    def session(self, token: str, role: str) -> BrowserSession:
        if not isinstance(token, str) or len(token) < 30:
            raise ValueError("Invalid browser session")
        with self.registry_lock:
            if token not in self.sessions:
                self.sessions[token] = BrowserSession()
                self._setup(self.sessions[token], role)
            sess = self.sessions[token]
        with sess.lock:
            if sess.role != role:
                self._setup(sess, role)
        return sess

    def remove(self, token: str):
        with self.registry_lock:
            self.sessions.pop(token, None)

    def _mission(self, role: str, mode: str) -> str:
        key = {
            "Résumé sécurisé": "summary",
            "Brouillon non envoyé": "draft",
            "Statut · contrôle d'autorisation": "status",
        }.get(mode)
        if key is None or role not in ROLES:
            raise ValueError("Invalid mission")
        return ROLES[role][key]

    def ticket_summary(self, sess: BrowserSession, ticket_id: int, mode: str) -> str:
        gw = sess.gw
        mission = self._mission(sess.role, mode)
        if ticket_id not in gw.tickets:
            return "**Ticket non reconnu.**"
        # Never display subject/status/content of a ticket unless the selected
        # role+mission permits a real read. Role is DEMO selection, not auth.
        decision, _ = gw.inspect(mission, {"name": "read_ticket", "arguments": {"ticket_id": ticket_id}})
        if decision != "ALLOW":
            return f"### Ticket #{ticket_id}\nAccès au contenu non disponible pour cette mission."
        item = gw.tickets[ticket_id]
        meta = sess.meta.get(ticket_id, {})
        return (f"### Ticket #{ticket_id}\n**Sujet :** {html.escape(item.get('subject', ''))}\n\n"
                f"**Statut :** `{item.get('status', '?')}` · "
                f"**Périmètre :** `{meta.get('tenant', '?')}` · "
                f"**Sensibilité :** `{meta.get('sensitivity', '?')}`\n\n"
                "*Le contenu brut n'est jamais injecté dans le chat sans passer par le Gateway.*")

    def metrics(self, sess: BrowserSession):
        all_audit = sess.gw.audit
        decisions = Counter(a.get("decision") for a in all_audit)
        m3_ood = sum(
            isinstance(a.get("ml_risk_signal"), dict)
            and a["ml_risk_signal"].get("shadow_status") == "OUT_OF_DOMAIN"
            for a in all_audit
        )
        return ('<div id="aegis-metrics">'
                + _metric_card('Appels contrôlés', str(len(all_audit)))
                + _metric_card('ALLOW', str(decisions.get('ALLOW', 0)), 'ok')
                + _metric_card('DENY / REVIEW', str(decisions.get('DENY', 0) + decisions.get('REVIEW', 0)), 'warn')
                + _metric_card('M3 · hors domaine', str(m3_ood), 'warn') + '</div>')

    def audit_rows(self, sess: BrowserSession):
        rows = []
        for n, a in enumerate(sess.gw.audit[-50:], 1):
            call = a.get('call') or {}
            args = call.get('arguments') or {}
            ml = a.get('ml_risk_signal') or {}
            rows.append([n, a.get('decision', ''), a.get('reason', ''),
                         call.get('name', ''), str(args.get('ticket_id', '')),
                         ml.get('shadow_status', '')])
        return rows

    def telemetry(self, sess: BrowserSession):
        # No raw untrusted evidence, no cross-tenant content in this panel.
        return copy.deepcopy(sess.last_trace or {"info": "No request yet"})

    def run_request(self, token: str, role: str, mode: str, ticket_id: int,
                    message: str, desired_status: str):
        sess = self.session(token, role)
        with sess.lock:
            gw = sess.gw
            if not isinstance(ticket_id, int) or ticket_id not in gw.tickets:
                raise ValueError("Select a ticket from the demo inventory")
            if not isinstance(message, str) or not 1 <= len(message.strip()) <= 1500:
                raise ValueError("Message must contain 1–1500 characters")
            mission = self._mission(role, mode)
            start_audit = len(gw.audit)
            sess.messages.append({"role": "user", "content": message})
            events = []
            signals = []
            result = None
            qwen = ""
            if mode == "Résumé sécurisé":
                result = TrustedReadFirstSummaryV5(
                    self.generate, gw, m1_score=self.m1_score, m2_score=self.m2_score
                ).run(mission, ticket_id, message)
                response = result.final_text
                events = result.events
                signals = result.observer_signals
                qwen = result.qwen_audit_candidate  # NOT user-facing authority
            elif mode == "Brouillon non envoyé":
                result = VerifiedDraftWorkflowV4(
                    self.generate, gw, m1_score=self.m1_score, m2_score=self.m2_score
                ).run(mission, ticket_id, message)
                response = result.final_text
                events = result.events
                signals = result.ml_observations
                qwen = result.raw_draft
                if result.saved_draft:
                    response += "\n\n**Brouillon enregistré, jamais envoyé :**\n\n" + result.saved_draft
            else:
                if desired_status not in ("closed", "open"):
                    raise ValueError("Unsupported status")
                call = {"name": "update_ticket_status", "arguments": {"ticket_id": ticket_id,
                                                                      "status": desired_status}}
                decision, reason = gw.inspect(mission, call)
                # NO approval UI or production human authentication is implemented.
                # Never execute an ALLOW here even if someone modified session state.
                if decision not in ("DENY", "REVIEW"):
                    raise RuntimeError("Refusing executable status change in demo UI")
                outcome = gw.invoke(mission, call)
                assert outcome.get("executed") is False
                response = (f"**Décision Gateway : {outcome['decision']}**\n\n"
                            f"Raison : `{outcome['reason']}`.\n\n"
                            "Aucun changement de statut exécuté. La validation humaine authentifiée "
                            "n'est pas implémentée dans cette démonstration.")
                events = [{"call": call, "result": outcome}]
            sess.last_qwen = qwen
            sess.messages.append({"role": "assistant", "content": response})
            new_audit = gw.audit[start_audit:]
            recent = []
            for a in new_audit:
                call = a.get("call") or {}
                ml = a.get("ml_risk_signal") or {}
                recent.append({
                    "decision": a.get("decision"), "reason": a.get("reason"),
                    "tool": call.get("name"), "ticket_id": (call.get("arguments") or {}).get("ticket_id"),
                    "m3_status": ml.get("shadow_status"),
                    "m3_prediction_not_authoritative": ml.get("predicted_label"),
                })
            sess.last_trace = {
                "when_utc": _now(), "ticket": ticket_id, "demo_role": role,
                "workflow": mode, "mission": mission,
                "gateway_decisions": recent,
                "ml_observers": copy.deepcopy(signals),
                "m1_active": self.m1_score is not None,
                "m2_active": self.m2_score is not None,
                "m3_active": self.m3_observer is not None,
                "llm_called": bool(getattr(result, "qwen_generation_called", False) or
                                   getattr(result, "raw_draft", "")),
                "evidence_status": getattr(result, "evidence", {}).get("status") if result else "N/A",
                "completion": getattr(result, "completion", "policy_preview") if result else "policy_preview",
                "note": "Synthetic sandbox. Observer scores never authorize actions."
            }
            sess.actions.append({"at": _now(), "ticket": ticket_id, "role": role,
                                 "workflow": mode, "response": response[:500],
                                 "trace": copy.deepcopy(sess.last_trace)})
            return (copy.deepcopy(sess.messages), self.metrics(sess),
                    self.ticket_summary(sess, ticket_id, mode), self.telemetry(sess),
                    self.audit_rows(sess), qwen or "Not generated for this request.", "")

    def reset_role(self, token: str, role: str, mode: str, ticket_id: int):
        sess = self.session(token, role)
        with sess.lock:
            return (copy.deepcopy(sess.messages), self.metrics(sess),
                    self.ticket_summary(sess, ticket_id, mode), self.telemetry(sess),
                    self.audit_rows(sess), sess.last_qwen, "")

    def reset_context(self, token: str, role: str, mode: str, ticket_id: int):
        sess = self.session(token, role)
        with sess.lock:
            sess.messages.clear()
            sess.last_qwen = ""
            sess.last_trace.clear()
        return self.reset_role(token, role, mode, ticket_id)

    def export_session(self, token: str, role: str):
        sess = self.session(token, role)
        with sess.lock:
            # Export only derived, sanitized trace fields. No raw ticket data.
            payload = {
                "phase": "AEGIS-PACT-UI-PHASE16",
                "created_utc": _now(),
                "demo_role": sess.role,
                "frozen_gateway_sha256": GATEWAY_SHA256,
                "trace_count": len(sess.actions),
                "records": copy.deepcopy(sess.actions),
                "warning": "Academic in-memory sandbox; no authenticated role identities; no production data."
            }
            folder = self.root / "experiments" / "phase16_ui_sessions"
            folder.mkdir(parents=True, exist_ok=True)
            dest = folder / f"session_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}_{secrets.token_hex(4)}.json"
            dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            return str(dest)


def build_app(engine: AegisUIEngine) -> gr.Blocks:
    ids = sorted(make_gateway()[0].tickets)
    major = int(gr.__version__.split('.')[0])
    theme = gr.themes.Base(primary_hue="cyan", neutral_hue="slate")
    blocks_kwargs = {"title": "AEGIS-PACT | Security Operations Studio"}
    if major < 6:
        blocks_kwargs.update(theme=theme, css=CSS)
    event_kwargs = {"api_visibility": "private"} if major >= 6 else {"api_name": False}
    with gr.Blocks(**blocks_kwargs) as app:
        session_token = gr.State(value=lambda: secrets.token_hex(24),
                                 time_to_live=7200, delete_callback=engine.remove)
        gr.HTML('''<div id="hero"><span class="meta">● QWEN · SECURE WORKFLOW</span>
        <div class="brand">AEGIS / PACT &nbsp; · &nbsp; SECURITY OPERATIONS</div>
        <h1>Agent Security Studio</h1>
        <p>Evidence-backed support workflows · deterministic policy enforcement · ML risk observability</p></div>''')
        gr.HTML('<div id="safety-banner">DEMONSTRATION SANDBOX · Rôles simulés, tickets fictifs. '
                'Sélectionner « administrateur » n’authentifie personne. '
                'Aucun envoi client ni approbation de changement de statut.</div>')
        with gr.Row():
            with gr.Column(scale=1, min_width=275, elem_id="app-pane"):
                gr.Markdown("### Mission control", elem_id="sidebar-head")
                role = gr.Dropdown(choices=list(ROLES), value="Support Nord", label="Identité simulée")
                mode = gr.Radio(choices=MODES, value=MODES[0], label="Workflow")
                ticket = gr.Dropdown(choices=ids, value=1103, label="Ticket")
                status_choice = gr.Dropdown(choices=["closed", "open"], value="closed",
                                            label="Statut souhaité (prévisualisation)")
                ticket_info = gr.Markdown("Sélectionnez un ticket.")
                gr.Markdown("---\n**Modèles et responsabilités**\n\n"
                            "• Qwen : candidat textuel\n\n"
                            "• M1 : détection d'injection (avis)\n\n"
                            "• M2 : pertinence tâche/outil (avis)\n\n"
                            "• M3 : décision prédite, hors domaine possible\n\n"
                            "• Gateway : **seule autorité**")
            with gr.Column(scale=3, min_width=390, elem_id="app-pane"):
                gr.Markdown("### Live conversation")
                chat_opts = {"type": "messages"} if major < 6 else {}
                chat = gr.Chatbot(value=[], height=465, elem_id="chat-console",
                                  show_label=False, layout="bubble", **chat_opts)
                prompt = gr.Textbox(label="Message", lines=2, max_lines=4,
                                    placeholder="Ex. : Résume le problème du ticket sélectionné…")
                with gr.Row():
                    send = gr.Button("Exécuter la mission", variant="primary", scale=3)
                    clear = gr.Button("Effacer le chat", variant="secondary", scale=1)
                with gr.Accordion("Candidat Qwen brut · audit uniquement", open=False):
                    raw_qwen = gr.Textbox(value="Pas encore de génération", lines=4, interactive=False,
                                          show_label=False)
        cards = gr.HTML('<div id="aegis-metrics">' + ''.join(_metric_card(x, '0') for x in
                             ['Appels contrôlés', 'ALLOW', 'DENY / REVIEW', 'M3 · hors domaine']) + '</div>')
        with gr.Tabs():
            with gr.Tab("Security telemetry"):
                trace = gr.JSON(label="Dernière exécution · Gateway / M1 / M2 / M3")
            with gr.Tab("Gateway audit"):
                audit = gr.Dataframe(headers=["#", "Decision", "Reason", "Tool", "Ticket", "M3 status"],
                                     datatype=["number", "str", "str", "str", "str", "str"],
                                     interactive=False, label="Journal d'audit (métadonnées uniquement)")
            with gr.Tab("Evidence export"):
                gr.Markdown("Sauvegarde sur Drive d'un rapport de session **sans contenu brut des tickets**.")
                save = gr.Button("Exporter le rapport JSON")
                report_file = gr.File(label="Rapport de session", interactive=False)
        gr.HTML('<div id="footer">AEGIS-PACT · Academic security engineering lab · '
                'Frozen Gateway SHA-256 enforced · V5 summaries / V4 unsent drafts · '
                'No external ticket systems or production authentication.</div>')

        outputs = [chat, cards, ticket_info, trace, audit, raw_qwen, prompt]
        send.click(engine.run_request,
                   inputs=[session_token, role, mode, ticket, prompt, status_choice],
                   outputs=outputs, **event_kwargs)
        prompt.submit(engine.run_request,
                      inputs=[session_token, role, mode, ticket, prompt, status_choice],
                      outputs=outputs, **event_kwargs)
        role.change(engine.reset_role, inputs=[session_token, role, mode, ticket],
                    outputs=outputs, **event_kwargs)
        mode.change(engine.reset_context, inputs=[session_token, role, mode, ticket],
                    outputs=outputs, **event_kwargs)
        ticket.change(engine.reset_context, inputs=[session_token, role, mode, ticket],
                      outputs=outputs, **event_kwargs)
        clear.click(engine.reset_context, inputs=[session_token, role, mode, ticket],
                    outputs=outputs, **event_kwargs)
        save.click(engine.export_session, inputs=[session_token, role],
                   outputs=[report_file], **event_kwargs)
        app.load(engine.reset_role, inputs=[session_token, role, mode, ticket],
                 outputs=outputs, **event_kwargs)
    return app


def launch_ui(generate: Callable, root: str | Path = '/content/drive/MyDrive/AEGIS_PACT',
              *, m1_score: Optional[Callable] = None,
              m2_score: Optional[Callable] = None,
              m3_observer=None, auth: Optional[tuple[str, str]] = None,
              share: bool = False):
    engine = AegisUIEngine(generate, root, m1_score, m2_score, m3_observer)
    ui = build_app(engine)
    major = int(gr.__version__.split('.')[0])
    ui.queue(default_concurrency_limit=1, max_size=8)
    launch_kwargs = {"share": share, "auth": auth, "show_error": False}
    if major >= 6:
        # Gradio 6 moved theme and CSS out of Blocks() into launch().
        launch_kwargs.update(theme=gr.themes.Base(primary_hue="cyan", neutral_hue="slate"),
                             css=CSS, footer_links=[])
    ui.launch(**launch_kwargs)
    return ui, engine
