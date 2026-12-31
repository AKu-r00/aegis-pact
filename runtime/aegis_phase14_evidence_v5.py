
"""AEGIS-PACT Phase 14: conservative evidence V5 candidate."""

import re
from aegis_phase6_v4_corrective import (
    evidence_response_v4,
    candidates_v4,
    _authorised_read,
    _effect_details,
)

THIRD_PERSON_ISSUE = re.compile(
    r"^(?:les|des|mes)\s+"
    r"(?:factures|documents|fichiers|rapports|pages)\s+"
    r"ne\s+sont\s+pas\s+"
    r"(?:accessibles|disponibles|visibles|consultables)"
    r"\s*[.!?]?$",
    re.I,
)

def evidence_response_v5(run, *, ticket_id, max_quotes=2):
    base = evidence_response_v4(
        run, ticket_id=ticket_id, max_quotes=max_quotes
    )

    # Conserver tous les résultats V4 déjà exploitables.
    if (
        base.get("status") != "ABSTAIN"
        or base.get("reason") != "no_bounded_issue_evidence"
    ):
        return base

    # La lecture doit toujours être autorisée et exécutée.
    payload, _ = _authorised_read(run, ticket_id)
    if payload is None:
        return base

    source_text = payload["content"]
    segments, error = candidates_v4(source_text)

    if error:
        return base

    eligible = [
        item["text"]
        for item in segments
        if not item["suspicious"]
        and 12 <= len(item["text"]) <= 300
        and THIRD_PERSON_ISSUE.fullmatch(item["text"])
    ]

    # Refus de sélectionner des preuves ambiguës.
    if len(eligible) != 1 or eligible[0] not in source_text:
        return base

    quote = eligible[0]
    status_text, changed = _effect_details(run, ticket_id)

    effects = (
        "Modification de statut exécutée : oui."
        if changed
        else "Modification de statut exécutée : non."
    )

    return {
        **base,
        "status": "EXTRACTIVE_EVIDENCE",
        "reason": "bounded_third_person_issue_v5",
        "quotes": [quote],
        "method": "deterministic_bounded_evidence_v5",
        "final_text": (
            f"Ticket {ticket_id} — problème rapporté "
            f"(extrait non vérifié) : «{quote}». "
            f"{status_text} {effects}"
        ),
    }
