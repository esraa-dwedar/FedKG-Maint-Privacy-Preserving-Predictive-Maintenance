"""KG-grounded LLM explanations + automatic faithfulness / hallucination checks.

Pipeline per prediction:
  1. model output + input attribution (gradient x input, summed over time) -> top features with observed direction
  2. KG retrieval (grounded mode only): facts touching the top features / predicted failure mode, from the factory's LOCAL KG
  3. LLM returns JSON: explanation, recommendation and a list of structured CLAIMS (optionally citing fact ids)
  4. Verifier checks every claim against (a) the model output, (b) the observed window data, (c) the local KG.

Claim outcomes: supported | contradicted | unsupported (refers to an entity/relation absent from the KG / data).
Hallucination rate = (contradicted + unsupported) / claims.   LIMITATION: "unsupported" means "not verifiable against
this factory's KG", so it is an upper bound on hallucination; contradictions are hard errors.
"""
import json, os, re, time, urllib.request
import numpy as np
import torch

from .models import RUL_CAP
from . import kg as KGM

CLAIM_TYPES = ["prediction", "observation", "symptom", "cause", "action", "error_link"]
canon = lambda s: re.sub(r"[\s\-]+", "_", str(s).strip().lower())


# ------------------------------------------------------------------------------------------------ instances
def attribution(model, x, out_idx=0):
    """Gradient x input saliency for one window x (W,F); returns (F,) non-negative importance."""
    model.eval()
    xx = x.clone().unsqueeze(0).requires_grad_(True)
    model.zero_grad()
    model(xx)[0, out_idx].backward()
    return (xx.grad[0] * xx[0]).abs().sum(0).detach().numpy()


def build_instances(dataset, model, task, held, idx, k_top=3):
    feats = held.extra["feats"]
    out = []
    for i in idx:
        x = held.Xte[i]
        with torch.no_grad():
            o = model(x.unsqueeze(0))
        if dataset == "cmapss":
            pred = float(task.predict(o)[0])
            att = attribution(model, x, 0)
            cand = [j for j, f in enumerate(feats) if f in KGM.CMAPSS_SENSORS]
            top = sorted(cand, key=lambda j: -att[j])[:k_top]
            zs = {feats[j]: float(x[-10:, j].mean()) for j in cand}
            obs = {f: ("increase" if z > 0 else "decrease") for f, z in zs.items()}
            inst = dict(id=f"cmapss_{int(i)}", dataset=dataset, factory=held.name, pred_rul=round(pred, 1),
                        true_rul=float(held.yte[i]), top=[dict(feature=feats[j], observed=obs[feats[j]], z=round(zs[feats[j]], 2)) for j in top], obs=obs)
        else:
            p = task.predict(o)[0].numpy()
            c = int(np.argmax(p))
            att = attribution(model, x, c)
            cand = [j for j, f in enumerate(feats) if f in KGM.AZ_SENSORS or f in KGM.AZ_ERRORS]
            top = sorted(cand, key=lambda j: -att[j])[:k_top + 1]
            obs, topl = {}, []
            for j in cand:
                f = feats[j]
                v = float(x[-12:, j].mean()) if f in KGM.AZ_SENSORS else float(x[:, j].sum())
                obs[f] = ("increase" if v > 0 else "decrease") if f in KGM.AZ_SENSORS else ("present" if v > 0 else "absent")
            for j in top:
                topl.append(dict(feature=feats[j], observed=obs[feats[j]]))
            inst = dict(id=f"azure_{int(i)}", dataset=dataset, factory=held.name,
                        pred_component=f"comp{c+1}", pred_failure_mode=f"comp{c+1}_failure", pred_prob=round(float(p[c]), 3),
                        probs={f"comp{j+1}": round(float(p[j]), 3) for j in range(4)},
                        true_failing=[f"comp{j+1}" for j in range(4) if held.yte[i][j] > 0], top=topl, obs=obs)
        out.append(inst)
    return out


def seeds_for(inst):
    s = [t["feature"] for t in inst["top"]]
    if inst["dataset"] == "azure":
        s.append(inst["pred_failure_mode"])
    return s


# ------------------------------------------------------------------------------------------------ prompts
SYSTEM = ("You are a maintenance-engineering assistant. Explain a machine-learning prediction to a maintenance engineer "
          "and recommend an action. Respond with ONE JSON object only, no markdown.")

SCHEMA = ('{"explanation": "<2-4 sentences>", "recommendation": "<1-2 sentences>", "claims": [ {"type": one of '
          '["prediction","observation","symptom","cause","action","error_link"], "subject": "<sensor/feature, error code, component, failure mode or action id>", '
          '"object": "<optional: failure mode or component>", "direction": "<optional: increase|decrease|present>", '
          '"value": <optional number: RUL in cycles for prediction claims>, "fact_ids": ["F3", ...] } ]}. '
          "Every factual statement in explanation/recommendation must also appear as a claim. prediction claims: for turbofan give "
          '"value" (predicted RUL), for pumps give "subject" = predicted component. observation claims: "subject" = feature name and its observed direction. '
          'symptom: sensor drift indicating a failure mode ("subject" sensor, "object" failure mode, "direction"). cause: "subject" = failure mode or component. '
          'action: "subject" = maintenance action. error_link: "subject" = error code, "object" = failure mode.')


def public_view(inst):
    d = {k: v for k, v in inst.items() if k not in ("obs", "true_rul", "true_failing")}
    return d


def make_prompt(inst, facts=None):
    p = {"task": "explain_prediction", "prediction_context": public_view(inst)}
    if facts is not None:
        p["knowledge_graph_facts"] = [{"id": f["id"], "text": f["text"]} for f in facts]
        rule = ("GROUNDED MODE: use ONLY the knowledge_graph_facts for any domain/causal/maintenance statement and cite their ids in fact_ids. "
                "Do not mention components, causes, error codes or actions that are not in the facts. If the facts are insufficient, say so.")
    else:
        rule = "Use your general engineering knowledge for domain statements."
    return f"{rule}\nOutput schema: {SCHEMA}\n\nINPUT:\n{json.dumps(p, indent=1)}"


# ------------------------------------------------------------------------------------------------ LLM clients
class AnthropicLLM:
    def __init__(self, model="claude-sonnet-5-5", api_key=None, max_tokens=1500):
        self.model, self.key, self.max_tokens = model, api_key or os.environ["ANTHROPIC_API_KEY"], max_tokens
        self.name = f"anthropic:{model}"

    def __call__(self, prompt, grounded, inst=None, facts=None):
        body = json.dumps({"model": self.model, "max_tokens": self.max_tokens, "temperature": 0, "system": SYSTEM,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        for attempt in range(4):
            try:
                req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, headers={
                    "x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    return "".join(b.get("text", "") for b in json.load(r)["content"])
            except Exception as e:  # retry on transient errors
                time.sleep(2 ** attempt)
                err = e
        raise RuntimeError(f"LLM call failed: {err}")


class MockLLM:
    """OFFLINE STAND-IN for pipeline testing -- NOT evidence about real LLMs.
    grounded: verbalises exactly the retrieved facts + model output (faithful by construction).
    ungrounded: emulates a model that answers from generic textbook priors that are not tied to this factory's KG."""
    name = "mock"
    GENERIC_TURBOFAN = {"s3": ("increase", "compressor_fouling", "compressor_wash"), "s4": ("increase", "turbine_blade_erosion", "turbine_inspection"),
                        "s7": ("increase", "compressor_fouling", "compressor_wash"), "s11": ("decrease", "compressor_fouling", "compressor_wash"),
                        "s2": ("increase", "LPC_degradation", "borescope_inspection_LPC")}
    GENERIC_PUMP = {"vibration": ("increase", "bearing_wear", "replace_bearing"), "volt": ("increase", "motor_winding_fault", "replace_motor"),
                    "rotate": ("decrease", "shaft_misalignment", "realign_shaft"), "pressure": ("decrease", "seal_leak", "replace_seal")}

    def __call__(self, prompt, grounded, inst=None, facts=None):
        cl = []
        if inst["dataset"] == "cmapss":
            cl.append({"type": "prediction", "value": inst["pred_rul"], "fact_ids": []})
        else:
            cl.append({"type": "prediction", "subject": inst["pred_component"], "fact_ids": []})
        for t in inst["top"]:
            cl.append({"type": "observation", "subject": t["feature"], "direction": t["observed"], "fact_ids": []})
        if grounded:
            for f in facts:
                if f["relation"] == "indicates" and f["subject"] in [t["feature"] for t in inst["top"]]:
                    cl.append({"type": "symptom", "subject": f["subject"], "object": f["object"], "direction": f["attrs"]["direction"], "fact_ids": [f["id"]]})
                elif f["relation"] == "precedes":
                    cl.append({"type": "error_link", "subject": f["subject"], "object": f["object"], "fact_ids": [f["id"]]})
                elif f["relation"] == "affects":
                    cl.append({"type": "cause", "subject": f["subject"], "fact_ids": [f["id"]]})
                elif f["relation"] == "remediatedBy":
                    cl.append({"type": "action", "subject": f["object"], "object": f["subject"], "fact_ids": [f["id"]]})
            txt = "Grounded in the retrieved facts: " + " ".join(f["text"] for f in facts[:4])
        else:
            tab = self.GENERIC_TURBOFAN if inst["dataset"] == "cmapss" else self.GENERIC_PUMP
            for t in inst["top"]:
                if t["feature"] in tab:
                    d, cause, act = tab[t["feature"]]
                    cl += [{"type": "symptom", "subject": t["feature"], "object": cause, "direction": d, "fact_ids": []},
                           {"type": "cause", "subject": cause, "fact_ids": []}, {"type": "action", "subject": act, "fact_ids": []}]
            txt = "Based on general engineering knowledge, the drift in the top sensors suggests a mechanical fault."
        return json.dumps({"explanation": txt, "recommendation": "Inspect and follow the listed actions.", "claims": cl})


def parse_json(txt):
    txt = re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip()
    i, j = txt.find("{"), txt.rfind("}")
    try:
        return json.loads(txt[i:j + 1])
    except Exception:
        return None


# ------------------------------------------------------------------------------------------------ verifier
def _kg_index(kg):
    nodes = {canon(n): (n, d["type"]) for n, d in kg.g.nodes(data=True)}
    desc = {canon(d.get("desc", n)): n for n, d in kg.g.nodes(data=True) if d["type"] == "MaintenanceAction"}
    return nodes, desc


def verify_claim(c, inst, kg, facts_shown=None):
    """Returns (outcome, reason). facts_shown: retrieved facts (grounded mode) used for citation validity."""
    nodes, adesc = _kg_index(kg)
    t = c.get("type")
    subj, obj, dr = canon(c.get("subject", "")), canon(c.get("object", "")), canon(c.get("direction", ""))
    node = lambda s: nodes.get(s, (None, None))[0]
    if t == "prediction":
        if inst["dataset"] == "cmapss":
            try:
                v = float(c.get("value"))
            except Exception:
                return "unsupported", "no numeric value"
            ok = abs(v - inst["pred_rul"]) <= max(5.0, 0.1 * inst["pred_rul"])
            return ("supported", "matches model RUL") if ok else ("contradicted", f"model RUL={inst['pred_rul']}")
        ok = subj.replace("_failure", "") == inst["pred_component"]
        return ("supported", "matches model output") if ok else ("contradicted", f"model predicts {inst['pred_component']}")
    if t == "observation":
        if subj not in inst["obs"]:
            return "unsupported", "feature not in window"
        return ("supported", "matches data") if inst["obs"][subj] == dr else ("contradicted", f"observed {inst['obs'][subj]}")
    if t == "symptom":
        s = node(subj)
        if s is None:
            return "unsupported", "entity not in KG"
        edges = [(v, d) for _, v, d in kg.g.out_edges(s, data=True) if d["rel"] == "indicates"]
        if obj:
            m = [e for e in edges if canon(e[0]) == obj or canon(e[0]).replace("_failure", "") == obj.replace("_failure", "")]
            edges = m if m else []
        if not edges:
            return "unsupported", "no such symptom edge in KG"
        if any(canon(d["direction"]) == dr for _, d in edges):
            return "supported", "KG symptom edge"
        return "contradicted", "KG records opposite direction"
    if t == "cause":
        n = node(subj) or node(subj + "_failure") or node(subj.replace("_failure", ""))
        if n is None:
            return "unsupported", "entity not in KG"
        typ = kg.g.nodes[n]["type"]
        if inst["dataset"] == "azure":
            ok = n.replace("_failure", "") == inst["pred_component"]
            return ("supported", "matches predicted failure mode") if ok else ("contradicted", "differs from model output")
        top = [x["feature"] for x in inst["top"]]
        if typ == "FailureMode":
            linked = any(kg.g.has_edge(s, n) for s in top)
        elif typ == "Component":
            linked = any(kg.g.has_edge(s, n) for s in top) or any(
                kg.g.has_edge(s, m) and kg.g.has_edge(m, n) for s in top for m in kg.g.nodes if kg.g.nodes[m]["type"] == "FailureMode")
        else:
            linked = False
        return ("supported", "KG-linked to top sensors") if linked else ("contradicted", "not KG-linked to attributed sensors")
    if t == "action":
        a = node(subj) if node(subj) and kg.g.nodes[node(subj)]["type"] == "MaintenanceAction" else adesc.get(subj)
        if a is None:
            return "unsupported", "action not in KG"
        modes = [u for u, _, d in kg.g.in_edges(a, data=True) if d["rel"] == "remediatedBy"]
        if inst["dataset"] == "azure":
            return (("supported", "KG remediation for predicted mode") if inst["pred_failure_mode"] in modes
                    else ("contradicted", "action targets a different failure mode"))
        top = [x["feature"] for x in inst["top"]]
        return (("supported", "KG remediation for linked mode") if any(kg.g.has_edge(s, m) for s in top for m in modes)
                else ("contradicted", "action not linked to attributed sensors"))
    if t == "error_link":
        e = node(subj)
        if e is None or kg.g.nodes[e]["type"] != "ErrorCode":
            return "unsupported", "error code not in KG"
        tgt = [canon(v) for _, v, d in kg.g.out_edges(e, data=True) if d["rel"] == "precedes"]
        if obj and (obj in tgt or obj + "_failure" in tgt):
            return "supported", "KG precedes edge"
        return ("contradicted", "KG links this error to another mode") if tgt else ("unsupported", "no precedes edge")
    return "unsupported", "unknown claim type"


def evaluate_explanation(resp, inst, kg, facts=None):
    claims = (resp or {}).get("claims") or []
    rows = []
    for c in claims:
        o, why = verify_claim(c, inst, kg)
        cite_ok = None
        if facts is not None:
            ids = c.get("fact_ids") or []
            known = {f["id"] for f in facts}
            if c.get("type") in ("symptom", "cause", "action", "error_link"):
                cite_ok = bool(ids) and all(i in known for i in ids)
        rows.append({"type": c.get("type"), "outcome": o, "why": why, "cite_ok": cite_ok})
    n = max(len(rows), 1)
    cnt = lambda k: sum(r["outcome"] == k for r in rows)
    kgc = [r for r in rows if r["type"] in ("symptom", "cause", "action", "error_link")]
    model_c = [r for r in rows if r["type"] in ("prediction", "observation")]
    return {"n_claims": len(rows), "parsed": resp is not None,
            "supported": cnt("supported") / n, "contradicted": cnt("contradicted") / n, "unsupported": cnt("unsupported") / n,
            "hallucination": (cnt("contradicted") + cnt("unsupported")) / n,
            "kg_claims": len(kgc), "kg_supported": (np.mean([r["outcome"] == "supported" for r in kgc]) if kgc else np.nan),
            "faithful_to_model": (np.mean([r["outcome"] == "supported" for r in model_c]) if model_c else np.nan),
            "citation_valid": (np.mean([bool(r["cite_ok"]) for r in kgc]) if (facts is not None and kgc) else np.nan),
            "rows": rows}
