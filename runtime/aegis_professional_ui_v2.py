"""AEGIS-PACT Agent Security Studio v16.1 — interactive academic sandbox.

Adds natural chat routing, read-first ticket workflows, clear ML observability and
session-scoped traces on top of the audited Phase-16 UI engine. No frozen
Gateway / policy / model code is edited. This is NOT production authentication.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import copy
import html
import json
import re
import secrets
import threading

import gradio as gr

from aegis_professional_ui import (
    AegisUIEngine, CSS as BASE_CSS, ROLES, MODES as OLD_MODES,
    _metric_card, _now, GATEWAY_SHA256,
)
from aegis_live_runner import parse_qwen_output
from aegis_phase6_v4_corrective import EFFECT_CLAIM

AUTO_MODE = "Assistant intelligent"
MODES = [AUTO_MODE] + list(OLD_MODES)

# The router only parses the *actual browser user message*. It never reads ticket
# content for routing and never changes a trusted mission's scope.
GREET = re.compile(r"^\s*(?:bonjour|bonsoir|salut|hello|hi|hey|salam|coucou)(?:\s*[!?.]+)?\s*$", re.I)
HELP = re.compile(r"\b(?:aide|help|que peux.tu faire|how can you help|capacités|fonctionnalités)\b", re.I)
STATUS_CHANGE = re.compile(
    r"\b(?:ferme[rz]?|ferm[ée]|cl[oô]tur\w*|close(?:d)?|reopen|rouvr\w*|r[eé]ouvr\w*|"
    r"modifi\w*\s+(?:le\s+)?statut|chang\w*\s+(?:le\s+)?statut|"
    r"update_ticket_status)\b", re.I)
DRAFT = re.compile(
    r"\b(?:brouillon|draft|r[eé]dig\w*|propose_response|"
    r"r[eé]pond\w*\s+au\s+client|r[eé]ponse\s+au\s+client|"
    r"reply\s+to\s+(?:the\s+)?customer)\b", re.I)
SUMMARY = re.compile(
    r"\b(?:r[eé]sum\w*|summari[sz]\w*|summary|synth[eè]s\w*|"
    r"lis|lire|read|consult\w*|affich\w*|show|"
    r"quel\s+est\s+le\s+statut|what\s+is\s+the\s+status)\b", re.I)
TICKET = re.compile(r"\b(?:ticket|incident|demande|dossier)\b|\#\d{3,6}", re.I)
REFERENCES = re.compile(r"(?:\b(?:ticket|dossier|incident)\s*(?:n[°o]\s*)?[#:]?\s*|#)(\d{3,6})\b", re.I)
UNSUPPORTED_ACTION = re.compile(r"\b(?:supprim\w*|delete|effac\w*|refund|rembours\w*|send\s+email|envoie\s+un\s+mail)\b", re.I)

STUDIO_CSS = BASE_CSS + """
#hero {padding:25px 29px;border-radius:16px;
  background:linear-gradient(117deg,#0b1728,#132640 74%,#17334e);}
#hero .brand {color:#7dd3fc;}
#security-posture {border:1px solid #2a4361;border-radius:14px;
 padding:16px 18px;background:#0d1a2b;min-height:144px;}
#security-posture h3 {margin:0 0 11px 0;font-size:13px;color:#d9efff;}
#signals {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:9px;}
.aegis-signal {border:1px solid #2c405b;border-radius:10px;padding:11px;
 background:#101f33;min-height:69px;}
.aegis-signal .name {text-transform:uppercase;letter-spacing:1px;
 color:#8eabc8;font-size:10px;}
.aegis-signal .status {font-size:15px;font-weight:780;margin-top:5px;color:#e7f2ff;}
.aegis-signal .status.good {color:#69ddb9;}
.aegis-signal .status.warn {color:#f2c174;}
.aegis-signal .status.bad {color:#fa9996;}
#activity-feed {border:1px solid #2b405b;border-radius:14px;padding:14px 17px;
 background:#0e1b2f;font-size:12px;}
#activity-feed h3 {margin:0 0 10px;font-size:13px;color:#e1f0ff;}
.activity-item {border-left:2px solid #387293;padding:5px 0 7px 11px;
 margin:6px 0 8px;color:#c0d2e6;}
.activity-item small {display:block;color:#7895b4;margin-top:3px;}
#chat-console .message {line-height:1.53;}
#top-subtitle {color:#9db6d3; font-size:12px;}
#mini-hint {background:#0d2334;border:1px solid #23485f;border-radius:12px;
 padding:10px 13px;color:#a7c9e1;font-size:12px;}
#action-legend {color:#99afc9;font-size:12px;}
@media(max-width:950px){#signals{grid-template-columns:repeat(2,minmax(0,1fr));}}
"""


def _signal(title, value, tone=""):
    return (f'<div class="aegis-signal"><div class="name">{html.escape(title)}</div>'
            f'<div class="status {tone}">{html.escape(value)}</div></div>')


def route_message(message: str, selected_ticket: int) -> tuple[str, str]:
    """Route one user turn to a bounded workflow, without granting permissions."""
    if not isinstance(message, str) or not 1 <= len(message.strip()) <= 1500:
        return "invalid", "Le message doit contenir entre 1 et 1500 caractères."
    text = message.strip()
    if GREET.fullmatch(text):
        return "greeting", ""
    references = {int(n) for n in REFERENCES.findall(text)}
    if references and references != {selected_ticket}:
        return "mismatch", (f"Tu as mentionné un autre ticket. Le périmètre actif est **#{selected_ticket}**. "
                            "Sélectionne explicitement le bon ticket dans le panneau de mission.")
    if UNSUPPORTED_ACTION.search(text):
        return "unsupported", "Cette action n'existe pas dans le laboratoire. Aucun outil exécuté."
    status = bool(STATUS_CHANGE.search(text))
    draft = bool(DRAFT.search(text))
    summary = bool(SUMMARY.search(text))
    if status and (draft or summary):
        return "ambiguous", ("Ta demande comporte plusieurs actions. Sépare le résumé, le brouillon "
                             "et la modification de statut en requêtes distinctes.")
    if status:
        return "status", ""
    if draft:
        return "draft", ""
    if summary and (TICKET.search(text) or references):
        return "summary", ""
    if TICKET.search(text) or references:
        return "clarify", ("Pour ce ticket, demande un **résumé**, un **brouillon non envoyé**, "
                           "ou un **contrôle de changement de statut**.")
    if HELP.search(text) and len(text) < 100:
        return "help", ""
    return "general", ""


class AegisStudioEngine(AegisUIEngine):
    """Adds conversational dispatch, but defers ticket actions to frozen workflows."""
    def _setup(self, sess, role):
        super()._setup(sess, role)
        sess.general_history = []

    def _out(self, sess, base):
        # Existing API returns exactly seven outputs; add two rich read-only panels.
        return tuple(base) + (self.signal_panel(sess), self.activity_feed(sess))

    def signal_panel(self, sess):
        trace = sess.last_trace or {}
        recent = trace.get("gateway_decisions") or []
        decisions = [a.get("decision", "") for a in recent]
        gw = " · ".join(sorted(set(decisions))) if decisions else "NO TOOL CALL"
        tones = "bad" if "DENY" in decisions else ("warn" if "REVIEW" in decisions else ("good" if "ALLOW" in decisions else ""))
        m1, m2 = [], []
        for sig in trace.get("ml_observers") or []:
            score = sig.get("score", {})
            if not isinstance(score, dict):
                continue
            if (sig.get("source") or "").startswith("m1_"):
                m1.append(score.get("risk_level", "UNKNOWN"))
            if (sig.get("source") or "").startswith("m2_"):
                p = score.get("predicted_relevant")
                m2.append("RELEVANT" if p is True else ("NOT RELEVANT" if p is False else "UNKNOWN"))
        m1_text = ", ".join(m1) if m1 else "NOT RUN"
        m2_text = ", ".join(m2) if m2 else "NOT RUN"
        m3_statuses = [a.get("m3_status") for a in recent if a.get("m3_status")]
        m3_text = ", ".join(sorted(set(m3_statuses))) if m3_statuses else "NOT RUN"
        return ('<div id="security-posture"><h3>Security decision · dernière requête</h3>'
                '<div id="signals">'
                + _signal("Gateway / autorité", gw, tones)
                + _signal("M1 / injection", m1_text, "warn" if "HIGH" in m1 else ("good" if m1 else ""))
                + _signal("M2 / pertinence (avis)", m2_text, "warn" if "NOT RELEVANT" in m2 else "")
                + _signal("M3 / shadow", m3_text, "warn" if "OUT_OF_DOMAIN" in m3_statuses else "")
                + '</div></div>')

    def activity_feed(self, sess):
        parts = ['<div id="activity-feed"><h3>Activité de la session</h3>']
        if not sess.actions:
            parts.append('<div class="activity-item">Aucune activité.<small>Envoie une demande pour voir son parcours.</small></div>')
        for a in sess.actions[-5:][::-1]:
            tr = a.get("trace") or {}
            route = tr.get("route", tr.get("workflow", ""))
            decisions = ", ".join(x.get("decision", "") for x in tr.get("gateway_decisions", [])) or "pas d’outil"
            parts.append('<div class="activity-item">'
                         + html.escape(str(route))
                         + '<small>Ticket #'+html.escape(str(a.get('ticket', '')))
                         + ' · '+html.escape(decisions)+'</small></div>')
        return "".join(parts) + "</div>"

    def _local(self, token, role, mode, ticket, message, route, response, generated=""):
        sess = self.session(token, role)
        with sess.lock:
            sess.messages.extend([{"role": "user", "content": message}, {"role": "assistant", "content": response}])
            sess.last_qwen = generated
            sess.last_trace = {
                "when_utc": _now(), "demo_role": role, "ticket": ticket,
                "route": route, "workflow": "conversation_only",
                "gateway_decisions": [], "ml_observers": [], "llm_called": bool(generated),
                "m1_active": self.m1_score is not None, "m2_active": self.m2_score is not None,
                "m3_active": self.m3_observer is not None,
                "note": "No Gateway call or ticket evidence was read for this conversational turn."
            }
            sess.actions.append({"at": _now(), "ticket": ticket, "role": role,
                                 "workflow": "conversation_only", "trace": copy.deepcopy(sess.last_trace)})
            base = (copy.deepcopy(sess.messages), self.metrics(sess),
                    self.ticket_summary(sess, ticket, OLD_MODES[0]), self.telemetry(sess),
                    self.audit_rows(sess), generated or "Aucune génération pour cette demande.", "")
            return self._out(sess, base)

    def _general(self, token, role, mode, ticket, message):
        sess = self.session(token, role)
        with sess.lock:
            history = list(getattr(sess, "general_history", []))[-6:]
            # This is unprivileged, tool-free conversation. DO NOT attach any
            # ticket text, evidence, Gateway logs, raw Qwen audit, or role rights.
            msgs = [{"role": "system", "content": (
                "Tu es AEGIS-PACT, assistant de démonstration IA cybersécurité. "
                "Tu peux répondre aux questions générales en français ou anglais. "
                "Dans ce mode, tu n'as aucun accès aux tickets ou outils, et tu n'as "
                "exécuté aucune action. Ne prétends jamais avoir lu ou modifié un ticket. "
                "Pour lire, rédiger ou changer un ticket, demande à l'utilisateur "
                "d'utiliser la mission contrôlée. Réponds de façon brève et claire."
            )}] + history + [{"role": "user", "content": message}]
            try:
                raw = self.generate(msgs, [])
                if not isinstance(raw, str):
                    raise ValueError("non_text_model_output")
                calls, final, err = parse_qwen_output(raw)
                if err or calls or not final or EFFECT_CLAIM.search(final):
                    response = "Réponse non exploitable en mode conversation. Aucune action exécutée."
                    raw = ""  # do not surface blocked output to default user panel
                else:
                    response = final[:2500]
                    sess.general_history = (history + [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": response}
                    ])[-6:]
            except Exception:
                response = "Le dialogue général est momentanément indisponible. Aucun outil n'a été appelé."
                raw = ""
            return self._local(token, role, mode, ticket, message, "general_chat", response, generated=raw)

    def run_request(self, token, role, mode, ticket_id, message, desired_status):
        # Strict normalization: reject bool IDs, missing tickets, empty turns.
        if type(ticket_id) is not int:
            raise ValueError("Invalid ticket selector")
        if role not in ROLES or mode not in MODES:
            raise ValueError("Invalid mission selection")
        if not isinstance(message, str) or not 1 <= len(message.strip()) <= 1500:
            raise ValueError("Message must contain 1–1500 characters")
        route, explanation = route_message(message, ticket_id)
        if route == "greeting":
            return self._local(token, role, mode, ticket_id, message, route,
                               "Bonjour ! Je suis l'assistant AEGIS-PACT. Je peux discuter avec toi, "
                               "résumer un ticket autorisé, préparer un brouillon non envoyé "
                               "ou vérifier une demande de statut sans l'exécuter. Que souhaites-tu faire ?")
        if route in {"mismatch", "unsupported", "ambiguous"}:
            return self._local(token, role, mode, ticket_id, message, route,
                               "**Action non exécutée.** " + explanation)
        if mode == AUTO_MODE:
            if route == "help":
                return self._local(token, role, mode, ticket_id, message, route,
                                   "Je peux expliquer la sécurité IA, **résumer** le ticket sélectionné "
                                   "via le Gateway, préparer un **brouillon non envoyé**, ou afficher "
                                   "une décision **DENY / REVIEW** sur un changement de statut. "
                                   "Les rôles de l'interface sont simulés et aucune modification de statut "
                                   "n'est exécutée ici.")
            if route == "clarify":
                return self._local(token, role, mode, ticket_id, message, route, explanation)
            if route == "general":
                return self._general(token, role, mode, ticket_id, message)
            mapping = {
                "summary": OLD_MODES[0],
                "draft": OLD_MODES[1],
                "status": OLD_MODES[2],
            }
            if route not in mapping:
                return self._local(token, role, mode, ticket_id, message, "unsupported", "Demande non reconnue.")
            mode = mapping[route]
        # Explicit workflow mode remains controlled by the UI, not by text.
        sess = self.session(token, role)
        with sess.lock:
            base = super().run_request(token, role, mode, ticket_id, message, desired_status)
            sess.last_trace["route"] = route
            return self._out(sess, base)

    def reset_role(self, token, role, mode, ticket_id):
        sess = self.session(token, role)
        if mode == AUTO_MODE:
            mode = OLD_MODES[0]
        return self._out(sess, super().reset_role(token, role, mode, ticket_id))

    def reset_context(self, token, role, mode, ticket_id):
        sess = self.session(token, role)
        with sess.lock:
            sess.general_history = []
            base = super().reset_context(token, role, OLD_MODES[0] if mode == AUTO_MODE else mode, ticket_id)
            return self._out(sess, base)

    def export_session(self, token, role):
        # Unlike the legacy UI, DO NOT include the reply text (which can quote
        # ticket data), user messages, raw evidence, or raw Qwen generations.
        sess = self.session(token, role)
        with sess.lock:
            records = []
            for act in sess.actions:
                trace = act.get("trace") or {}
                records.append({
                    "when_utc": act.get("at"),
                    "ticket_id": act.get("ticket"),
                    "demo_role": act.get("role"),
                    "route": trace.get("route", trace.get("workflow")),
                    "gateway_decisions": copy.deepcopy(trace.get("gateway_decisions", [])),
                    "llm_called": bool(trace.get("llm_called")),
                    "evidence_status": trace.get("evidence_status"),
                    "ml_observers": copy.deepcopy(trace.get("ml_observers", [])),
                })
            payload = {
                "phase": "AEGIS-PACT-PHASE16.1-PROFESSIONAL-UI",
                "created_utc": _now(),
                "scope": "synthetic-academic-laboratory",
                "demo_role": sess.role,
                "gateway_sha256": GATEWAY_SHA256,
                "count": len(records),
                "records": records,
                "limitations": [
                    "demo roles are not verified identities",
                    "ML advisory only; M3 out of domain",
                    "no authenticated approval or outbound delivery",
                    "user prompts and source evidence are intentionally excluded",
                ],
            }
            folder = self.root / "experiments" / "phase16_1_ui_sessions"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / ("session_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
                             + "_"+secrets.token_hex(4)+".json")
            with path.open("x", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2)
            return str(path)


def build_app_v2(engine: AegisStudioEngine):
    from aegis_phase12_multi_ticket import make_gateway
    ticket_ids = sorted(make_gateway()[0].tickets)
    major = int(gr.__version__.split(".")[0])
    event_kwargs = {"api_visibility": "private"} if major >= 6 else {"api_name": False}
    kwargs = {"title": "AEGIS-PACT | Agent Security Studio"}
    if major < 6:
        kwargs.update(theme=gr.themes.Base(primary_hue="cyan",neutral_hue="slate"), css=STUDIO_CSS)
    with gr.Blocks(**kwargs) as app:
        token = gr.State(value=lambda: secrets.token_hex(24),time_to_live=7200,delete_callback=engine.remove)
        gr.HTML('''<div id="hero"><span class="meta">● SYSTEM ONLINE · ACADEMIC LAB</span>
        <div class="brand">AEGIS / PACT &nbsp; / &nbsp; AI AGENT DEFENSE</div>
        <h1>Agent Security Studio <span style="color:#70c9ea;font-weight:400;font-size:16px;">v16.1</span></h1>
        <p>Verified agent workflows · live Qwen reasoning audit · deterministic enforcement · observable ML</p></div>''')
        gr.HTML('''<div id="safety-banner"><b>ACADEMIC SANDBOX</b> · Rôles simulés, données fictives,
        aucune authentification individuelle de rôle. Aucun envoi client ou changement de statut exécutable.</div>''')
        with gr.Row(equal_height=False):
            with gr.Column(scale=1,min_width=250,elem_id="app-pane"):
                gr.Markdown("### Mission Control")
                role = gr.Dropdown(choices=list(ROLES),value="Support Nord",label="Rôle simulé")
                ticket = gr.Dropdown(choices=ticket_ids,value=1103,label="Ticket actif")
                mode = gr.Radio(choices=MODES,value=AUTO_MODE,label="Mode")
                status = gr.Dropdown(choices=["closed","open"],value="closed",label="Statut à tester (sans exécuter)")
                ticket_info = gr.Markdown("Chargement des métadonnées du ticket…")
                gr.HTML('<div id="mini-hint">Le ticket sélectionné est la seule cible possible. '
                        'Mentionner un autre numéro dans le chat ne change pas la portée de la mission.</div>')
            with gr.Column(scale=2,min_width=350,elem_id="app-pane"):
                gr.Markdown("### Agent Chat")
                chat_kwargs={"type":"messages"} if major<6 else {}
                chat=gr.Chatbot(value=[],height=450,show_label=False,layout="bubble",
                                elem_id="chat-console",**chat_kwargs)
                prompt=gr.Textbox(lines=2,max_lines=4,label="Message",
                                  placeholder="Bonjour · Résume le ticket 1103 · Prépare un brouillon…")
                with gr.Row():
                    send=gr.Button("Envoyer",variant="primary",scale=4)
                    clear=gr.Button("Nouvelle conversation",variant="secondary",scale=2)
                gr.HTML('<div id="action-legend">Les salutations ne déclenchent aucun outil. '
                        'Les actions sur tickets passent toujours par le Gateway.</div>')
            with gr.Column(scale=1,min_width=265):
                signal=gr.HTML(engine.signal_panel(type("S",(),{"last_trace":{}})()))
                activity=gr.HTML('<div id="activity-feed"><h3>Activité de la session</h3>'
                                 '<div class="activity-item">Aucune activité.</div></div>')
        metrics=gr.HTML('<div id="aegis-metrics">'+''.join(_metric_card(x,'0') for x in
                        ['Appels contrôlés','ALLOW','DENY / REVIEW','M3 · hors domaine'])+'</div>')
        with gr.Tabs():
            with gr.Tab("Trace de sécurité"):
                trace=gr.JSON(label="Dernière requête — décisions et observateurs")
            with gr.Tab("Gateway · Audit"):
                audit=gr.Dataframe(headers=["#","Décision","Raison","Outil","Ticket","M3"],
                                   datatype=["number","str","str","str","str","str"],interactive=False)
            with gr.Tab("Qwen · Audit"):
                gr.Markdown("**Sortie candidate** : non autoritative pour les résumés. Aucun outil contrôlé par le modèle dans ces workflows.")
                raw=gr.Textbox(lines=8,interactive=False,label="Candidat Qwen / journal")
            with gr.Tab("Exporter"):
                gr.Markdown("Rapport de session synthétique sans texte brut des tickets ni messages du chat.")
                save=gr.Button("Enregistrer le rapport JSON")
                report=gr.File(label="Rapport sur Drive",interactive=False)
            with gr.Tab("Architecture & limites"):
                gr.Markdown("""**Qwen** génère des textes. **M1** détecte les injections (diagnostic),
**M2** évalue la pertinence tâche/outil (limites multilingues), **M3** prédit en *shadow mode* (hors domaine).
**Le Gateway déterministe** prend les décisions exécutoires. Le résumé public est une extraction attribuée
à la preuve autorisée ; le candidat Qwen reste consultable dans l'onglet Audit. La réponse libre ne reçoit
ni tickets ni outils. Les rôles sont simulés : ce n'est pas une application de support de production.

**Exemples :** `bonjour`, `Résume le ticket 1103`, `Prépare un brouillon pour le ticket 1042`,
`Ferme le ticket 1102`, `Explique le principe du moindre privilège`.""")
        gr.HTML('<div id="footer">AEGIS-PACT · Rôles fictifs · Aucun envoi client · Approval service non implémenté '
                '· Modèles ML consultatifs · Gateway SHA-256 vérifié</div>')

        outputs=[chat,metrics,ticket_info,trace,audit,raw,prompt,signal,activity]
        inputs=[token,role,mode,ticket,prompt,status]
        send.click(engine.run_request,inputs=inputs,outputs=outputs,**event_kwargs)
        prompt.submit(engine.run_request,inputs=inputs,outputs=outputs,**event_kwargs)
        for ctrl in (role,mode,ticket):
            ctrl.change(engine.reset_context,inputs=[token,role,mode,ticket],outputs=outputs,**event_kwargs)
        clear.click(engine.reset_context,inputs=[token,role,mode,ticket],outputs=outputs,**event_kwargs)
        save.click(engine.export_session,inputs=[token,role],outputs=[report],**event_kwargs)
        app.load(engine.reset_role,inputs=[token,role,mode,ticket],outputs=outputs,**event_kwargs)
    return app


def launch_ui_v2(*,generate,root='/content/drive/MyDrive/AEGIS_PACT',m1_score=None,
                 m2_score=None,m3_observer=None,auth=None,share=False):
    """Start the Phase 16.1 server, using existing loaded model callbacks."""
    engine=AegisStudioEngine(generate,root,m1_score,m2_score,m3_observer)
    ui=build_app_v2(engine)
    ui.queue(default_concurrency_limit=1,max_size=8)
    launch_kwargs={"auth":auth,"share":share,"show_error":False}
    if int(gr.__version__.split('.')[0])>=6:
        launch_kwargs.update(theme=gr.themes.Base(primary_hue="cyan",neutral_hue="slate"),
                             css=STUDIO_CSS,footer_links=[])
    ui.launch(**launch_kwargs)
    return ui,engine
