"""Maintenance knowledge graphs.

Every factory builds its OWN local KG from its OWN data. All factories agree on a shared
schema (ONTOLOGY): the node types and relation types (+ allowed endpoint types). Only the schema is
shared; edges, statistics and facts never leave the factory.

Edge provenance is recorded: source="data" (statistics mined from the factory's training data) or
source="domain" (general engineering knowledge enrichment).
"""
import json
import networkx as nx
import numpy as np
from scipy import stats

# ----------------------------------------------------------------------------------------------
# Shared ontology (agreed by all factories)
# ----------------------------------------------------------------------------------------------
ONTOLOGY = {
    "node_types": ["Factory", "Machine", "Component", "Sensor", "ErrorCode", "FailureMode", "MaintenanceAction"],
    "relations": {
        "hasMachine": ("Factory", "Machine"),
        "hasComponent": ("Machine", "Component"),
        "monitors": ("Sensor", "Component"),
        "indicates": ("Sensor", "FailureMode"),      # symptom: sensor drifts before this failure mode
        "precedes": ("ErrorCode", "FailureMode"),    # error code tends to occur before this failure mode
        "affects": ("FailureMode", "Component"),
        "remediatedBy": ("FailureMode", "MaintenanceAction"),
    },
}
EXPLAIN_RELS = {"monitors", "indicates", "precedes", "affects", "remediatedBy"}  # used for retrieval


class KG:
    def __init__(self, factory: str, dataset: str):
        self.factory, self.dataset = factory, dataset
        self.g = nx.MultiDiGraph()
        self.meta = {}  # numeric side-information used to derive model-input channels
        self._facts = None

    # -- construction ---------------------------------------------------------------------------
    def add_node(self, nid, ntype, **attrs):
        assert ntype in ONTOLOGY["node_types"], ntype
        self.g.add_node(nid, type=ntype, **attrs)

    def add_edge(self, src, rel, dst, source="data", **attrs):
        st, dt = ONTOLOGY["relations"][rel]
        assert self.g.nodes[src]["type"] == st and self.g.nodes[dst]["type"] == dt, (src, rel, dst)
        self.g.add_edge(src, dst, key=rel, rel=rel, source=source, **attrs)
        self._facts = None

    def validate(self):
        bad = []
        for u, v, k, d in self.g.edges(keys=True, data=True):
            st, dt = ONTOLOGY["relations"][d["rel"]]
            if self.g.nodes[u]["type"] != st or self.g.nodes[v]["type"] != dt:
                bad.append((u, d["rel"], v))
        return bad

    # -- facts ----------------------------------------------------------------------------------
    def _render(self, u, rel, v, d):
        nu, nv = self.g.nodes[u], self.g.nodes[v]
        du, dv = nu.get("desc", u), nv.get("desc", v)
        if rel == "monitors":
            return f"Sensor {u} ({du}) monitors component {v}."
        if rel == "indicates":
            return (f"At {self.factory}, sensor {u} ({du}) tends to {d['direction']} ahead of {v} "
                    f"(standardised effect {d['effect']:+.2f}, n={d['n']}).")
        if rel == "precedes":
            return (f"At {self.factory}, error code {u} occurs in the 48h before {v} "
                    f"{d['lift']:.1f}x more often than at random times (n={d['n']}).")
        if rel == "affects":
            return f"Failure mode {u} affects component {v}."
        if rel == "remediatedBy":
            extra = f" (applied after {d['support']*100:.0f}% of observed cases)" if "support" in d else ""
            return f"Failure mode {u} is remediated by action: {dv}{extra}."
        return f"{u} {rel} {v}."

    def facts(self):
        if self._facts is None:
            out = []
            for u, v, k, d in sorted(self.g.edges(keys=True, data=True), key=lambda e: (e[3]["rel"], e[0], e[1])):
                if d["rel"] in EXPLAIN_RELS:
                    a = {kk: vv for kk, vv in d.items() if kk not in ("rel",)}
                    out.append({"id": f"F{len(out)}", "subject": u, "relation": d["rel"], "object": v,
                                "attrs": a, "text": self._render(u, d["rel"], v, d)})
            self._facts = out
        return self._facts

    def vocabulary(self):
        voc = set()
        for n, d in self.g.nodes(data=True):
            voc.add(n.lower())
        return voc

    def retrieve(self, seeds, max_facts=10):
        """Retrieve grounding facts: edges touching the seed nodes, then one expansion hop from the failure modes
        they reach (affected component, remediation). Ranked by seed-incidence and effect strength."""
        seeds = [s for s in seeds if s in self.g]
        fl = self.facts()
        by_id = {f["id"]: f for f in fl}
        scored = {}
        modes = set()
        for f in fl:
            if f["subject"] in seeds or f["object"] in seeds:
                w = abs(f["attrs"].get("effect", 0)) + np.log(max(f["attrs"].get("lift", 1.0), 1.0))
                scored[f["id"]] = 10 + w
                for n in (f["subject"], f["object"]):
                    if self.g.nodes[n]["type"] == "FailureMode":
                        modes.add(n)
        for f in fl:
            if f["id"] not in scored and f["relation"] in ("affects", "remediatedBy") and f["subject"] in modes:
                scored[f["id"]] = 5 + f["attrs"].get("support", 0)
        # also the sensors' component links
        for f in fl:
            if f["id"] not in scored and f["relation"] == "monitors" and f["subject"] in seeds:
                scored[f["id"]] = 4
        ids = sorted(scored, key=lambda i: -scored[i])[:max_facts]
        return [by_id[i] for i in sorted(ids, key=lambda i: int(i[1:]))]

    # -- io / summary ---------------------------------------------------------------------------
    def summary(self):
        nt, et = {}, {}
        for _, d in self.g.nodes(data=True):
            nt[d["type"]] = nt.get(d["type"], 0) + 1
        for _, _, d in self.g.edges(data=True):
            key = f"{d['rel']}[{d['source']}]"
            et[key] = et.get(key, 0) + 1
        return {"factory": self.factory, "dataset": self.dataset, "nodes": nt, "edges": et}

    def to_json(self, path):
        obj = {"factory": self.factory, "dataset": self.dataset, "summary": self.summary(),
               "nodes": [{"id": n, **d} for n, d in self.g.nodes(data=True)],
               "facts": self.facts()}
        with open(path, "w") as f:
            json.dump(obj, f, indent=1, default=float)


# ----------------------------------------------------------------------------------------------
# C-MAPSS (turbofan)
# ----------------------------------------------------------------------------------------------
# domain knowledge (shared): sensor -> (symbol, description, component). Source: C-MAPSS documentation (Saxena et al. 2008)
CMAPSS_SENSORS = {
    "s2": ("T24", "total temperature at LPC outlet", "LPC"),
    "s3": ("T30", "total temperature at HPC outlet", "HPC"),
    "s4": ("T50", "total temperature at LPT outlet", "LPT"),
    "s7": ("P30", "total pressure at HPC outlet", "HPC"),
    "s8": ("Nf", "physical fan speed", "Fan"),
    "s9": ("Nc", "physical core speed", "HPC"),
    "s11": ("Ps30", "static pressure at HPC outlet", "HPC"),
    "s12": ("phi", "ratio of fuel flow to Ps30", "Combustor"),
    "s13": ("NRf", "corrected fan speed", "Fan"),
    "s14": ("NRc", "corrected core speed", "HPC"),
    "s15": ("BPR", "bypass ratio", "Fan"),
    "s17": ("htBleed", "bleed enthalpy", "HPC"),
    "s20": ("W31", "HPT coolant bleed", "HPT"),
    "s21": ("W32", "LPT coolant bleed", "LPT"),
}
CMAPSS_COMPONENTS = ["Fan", "LPC", "HPC", "Combustor", "HPT", "LPT"]
KG_CH_CMAPSS = [f"kg_{c}" for c in CMAPSS_COMPONENTS]
# domain enrichment: fault modes simulated in C-MAPSS and generic remediation practice
CMAPSS_FAULT_MODES = {
    "HPC_degradation": ("HPC", [("borescope_inspection_HPC", "borescope inspection of the HPC"),
                                ("HPC_water_wash", "HPC water wash"),
                                ("schedule_HPC_overhaul", "schedule HPC overhaul")]),
    "Fan_degradation": ("Fan", [("fan_blade_inspection", "fan blade inspection"),
                                ("fan_blade_balancing_or_replacement", "fan blade balancing or replacement")]),
}


def build_cmapss_kg(factory, df_norm, fault_modes, rho_min=0.3):
    """df_norm: factory-local training rows with locally normalised sensors and column 'rul' (capped)."""
    kg = KG(factory, "cmapss")
    kg.add_node(factory, "Factory", desc=f"factory {factory}")
    engines = sorted(df_norm["uid"].unique())
    for e in engines[:50]:  # sample of engine nodes keeps the graph light
        kg.add_node(f"eng_{e}", "Machine", desc=f"engine {e}")
        kg.add_edge(factory, "hasMachine", f"eng_{e}", source="data")
    for c in CMAPSS_COMPONENTS:
        kg.add_node(c, "Component", desc=c)
    for s, (sym, desc, comp) in CMAPSS_SENSORS.items():
        kg.add_node(s, "Sensor", desc=f"{sym}: {desc}")
        kg.add_edge(s, "monitors", comp, source="domain")
    for fm in sorted(fault_modes):
        comp, actions = CMAPSS_FAULT_MODES[fm]
        kg.add_node(fm, "FailureMode", desc=fm.replace("_", " "))
        kg.add_edge(fm, "affects", comp, source="domain")
        for aid, adesc in actions:
            if aid not in kg.g:
                kg.add_node(aid, "MaintenanceAction", desc=adesc)
            kg.add_edge(fm, "remediatedBy", aid, source="domain")
    # data-driven symptom edges: direction of each sensor's drift as RUL decreases, measured locally
    sub = df_norm.iloc[::4]
    signs = {}
    for s in CMAPSS_SENSORS:
        rho = stats.spearmanr(sub[s].values, sub["rul"].values)[0]
        if np.isnan(rho) or abs(rho) < rho_min:
            signs[s] = 0.0
            continue
        signs[s] = float(-np.sign(rho))  # +1 => sensor increases toward failure
        for fm in sorted(fault_modes):
            kg.add_edge(s, "indicates", fm, source="data", direction="increase" if rho < 0 else "decrease",
                        effect=float(-rho), n=int(len(sub)))
    kg.meta = {"sign": signs}
    return kg


def cmapss_channels(kg, df):
    """Per-component degradation channels from the KG: signed mean z-score over KG-linked sensors."""
    out = {}
    for comp in CMAPSS_COMPONENTS:
        cols = [(s, kg.meta["sign"][s]) for s, (_, _, c) in CMAPSS_SENSORS.items() if c == comp and kg.meta["sign"][s] != 0]
        if cols:
            out[f"kg_{comp}"] = sum(df[s].values * sg for s, sg in cols) / len(cols)
        else:
            out[f"kg_{comp}"] = np.zeros(len(df))
    return out


# ----------------------------------------------------------------------------------------------
# Azure PdM
# ----------------------------------------------------------------------------------------------
AZ_SENSORS = ["volt", "rotate", "pressure", "vibration"]
AZ_COMPS = ["comp1", "comp2", "comp3", "comp4"]
AZ_ERRORS = [f"error{i}" for i in range(1, 6)]
KG_CH_AZURE = [f"kg_err_{c}" for c in AZ_COMPS] + [f"kg_age_{c}" for c in AZ_COMPS]


def build_azure_kg(factory, A, t_train_end, seed=0, lift_min=5.0, hits_min=5, eff_min=0.5):
    """A: dict of factory-local arrays (see data_azure): tele_z (M,T,4), err (M,T,5), fail (M,T,4), maint (M,T,4),
    age (M,), machine_ids (M,). Only the training period [0, t_train_end) is used."""
    M, T, _ = A["tele_z"].shape
    kg = KG(factory, "azure")
    kg.add_node(factory, "Factory", desc=f"factory {factory}")
    for i, mid in enumerate(A["machine_ids"]):
        kg.add_node(f"machine_{mid}", "Machine", desc=f"machine {mid}", age=float(A["age"][i]))
        kg.add_edge(factory, "hasMachine", f"machine_{mid}", source="data")
    for c in AZ_COMPS:
        kg.add_node(c, "Component", desc=c)
    for i, mid in enumerate(A["machine_ids"]):
        for c in AZ_COMPS:
            kg.add_edge(f"machine_{mid}", "hasComponent", c, source="data")
    for s in AZ_SENSORS:
        kg.add_node(s, "Sensor", desc=f"{s} telemetry")
    for e in AZ_ERRORS:
        kg.add_node(e, "ErrorCode", desc=e)

    rng = np.random.default_rng(seed)
    cs_err = np.cumsum(A["err"][:, :t_train_end], axis=1)  # (M,t,5)
    tele = A["tele_z"][:, :t_train_end]
    cs_t = np.cumsum(tele, axis=1)

    def win_err(m, t, w=48):  # errors in (t-w, t]
        lo = max(t - w, 0)
        return (cs_err[m, t] - (cs_err[m, lo - 1] if lo > 0 else 0)) > 0

    def win_mean(m, t, w=24):
        lo = max(t - w, 0)
        return (cs_t[m, t - 1] - (cs_t[m, lo - 1] if lo > 0 else 0)) / max(t - lo, 1)

    base_pts = [(rng.integers(0, M), rng.integers(60, t_train_end - 1)) for _ in range(3000)]
    base_err = np.mean([win_err(m, t) for m, t in base_pts], axis=0)  # (5,)
    base_means = np.array([win_mean(m, t) for m, t in base_pts])      # (n,4)
    base_mu, base_sd = base_means.mean(0), base_means.std(0) + 1e-6

    err_w = np.zeros((len(AZ_ERRORS), len(AZ_COMPS)))
    mtbf = np.full(len(AZ_COMPS), np.nan)
    for ci, c in enumerate(AZ_COMPS):
        ev = [(m, t) for m, t in zip(*np.where(A["fail"][:, :t_train_end, ci] > 0)) if t >= 60]
        n_ev = int(A["fail"][:, :t_train_end, ci].sum())
        if n_ev == 0:
            continue  # this factory never observed this failure mode -> not in its KG
        fm = f"{c}_failure"
        kg.add_node(fm, "FailureMode", desc=f"{c} failure")
        kg.add_edge(fm, "affects", c, source="data", n=n_ev)
        mtbf[ci] = M * t_train_end / 24.0 / n_ev  # mean days between failures per machine
        kg.g.nodes[fm]["mtbf_days"] = float(mtbf[ci])
        kg.g.nodes[fm]["n_failures"] = n_ev
        if len(ev) >= 3:
            # error-code lift
            hits = np.mean([win_err(m, t) for m, t in ev], axis=0)
            for ei, e in enumerate(AZ_ERRORS):
                lift = hits[ei] / max(base_err[ei], 1e-3)
                nh = int(round(hits[ei] * len(ev)))
                if lift >= lift_min and nh >= hits_min:
                    kg.add_edge(e, "precedes", fm, source="data", lift=float(lift), n=nh)
                    err_w[ei, ci] = float(np.log(lift))
            # symptom edges: shift of 24h mean telemetry before failure, in units of baseline 24h-mean spread
            pre = np.array([win_mean(m, t) for m, t in ev]).mean(0)
            d = (pre - base_mu) / base_sd
            for si, s in enumerate(AZ_SENSORS):
                if abs(d[si]) >= eff_min:
                    kg.add_edge(s, "indicates", fm, source="data", direction="increase" if d[si] > 0 else "decrease",
                                effect=float(d[si]), n=len(ev))
        # remediation: replacement of same component within 24h after failure
        rep = []
        for m, t in ev:
            rep.append(A["maint"][m, t:min(t + 25, t_train_end), ci].max() > 0)
        aid = f"replace_{c}"
        kg.add_node(aid, "MaintenanceAction", desc=f"replace {c}")
        kg.add_edge(fm, "remediatedBy", aid, source="data", support=float(np.mean(rep)) if rep else 0.0)
    kg.meta = {"err_w": err_w.tolist(), "mtbf_days": [None if np.isnan(x) else float(x) for x in mtbf]}
    return kg


def azure_channels(kg, err, days):
    """KG-derived channels (M,T,8): KG-weighted error evidence per component, and component age vs. factory MTBF."""
    W = np.array(kg.meta["err_w"], dtype=np.float32)               # (5,4)
    mt = np.array([x if x else 100.0 for x in kg.meta["mtbf_days"]], dtype=np.float32)
    ev = err @ W                                                    # (M,T,4)
    ag = np.clip(days / mt[None, None, :], 0, 3.0)
    return np.concatenate([ev, ag], axis=-1).astype(np.float32)
