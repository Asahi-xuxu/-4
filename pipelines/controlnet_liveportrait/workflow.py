"""Join the planned slots and evaluate baseline plus repaired outputs."""

import csv
from collections import Counter

from .common import THRESHOLD, join_slots, open_png, read, safe_id, sha, verified, write, write_artifact


FILES = ("prepared.json", "generation.json", "repair.json")
MODES = ("E0", "local")


def load_run(run):
    prepared, baselines, repairs = (read(run/name) for name in FILES)
    for row in prepared:
        safe_id(row["sample"])
    a, b = join_slots(prepared, baselines, "generation"), join_slots(prepared, repairs, "repair")
    for sample, original in a.items():
        if original["status"] != b[sample]["status"]:
            raise ValueError(f"Repair changed the generation-availability status of {sample}")
    return prepared, a, b


def run_path(run, relative, digest):
    path = (run/relative).resolve()
    if not path.is_relative_to(run):
        raise ValueError(f"Run artifact outside the expected directory: {relative}")
    return verified(path, digest)


def lock_stage(config, run, stage, keys, inputs):
    from .common import config_path
    frozen = {name: sha(run/name) for name in inputs}
    frozen["asset_manifest_sha256"] = sha(config["_assets"])
    for key in keys:
        frozen[key] = str(config_path(config, key)) if key.endswith(("models", "weights")) else config.get(key)
    path = run/f"{stage}_contract.json"
    if path.exists() and read(path) != frozen:
        raise ValueError(f"{stage} inputs or options changed; use a fresh run directory")
    write(path, frozen)


def image_paths(run, member, baseline, local):
    return {
        "source": run_path(run, member["paths"]["source"], member["hashes"]["source"]),
        "mask": run_path(run, member["paths"]["mask"], member["hashes"]["mask"]),
        "E0": run_path(run, baseline["image"], baseline["sha256"]),
        "local": run_path(run, local["image"], local["sha256"]),
    }


def identity(config, run):
    from .evaluation import R50Evaluator, target_mask

    prepared, baselines, repairs = load_run(run)
    lock_stage(config, run, "identity", ("identity_models",), FILES)
    unavailable = {"status": "generation_unavailable", "recognized": None, "similarity": None}
    engine = None
    results = []
    for index, member in enumerate(prepared, 1):
        sample = member["sample"]
        checkpoint = run/"identity_records"/f"{sample}.json"
        if checkpoint.is_file():
            row = read(checkpoint)
        elif baselines[sample]["status"] != "generated":
            row = {"sample": sample, "source_target": None, **{mode: unavailable for mode in MODES}}
        else:
            if engine is None:
                engine = R50Evaluator(config)
            paths = image_paths(run, member, baselines[sample], repairs[sample])
            mask = target_mask(paths["mask"])
            face, candidates, reference = engine.source_face(paths["source"], mask)
            e0 = engine.score(paths["E0"], mask, reference)
            local = engine.score(paths["local"], mask, reference) if repairs[sample]["coverage"] == "replaced" else e0
            row = dict(sample=sample, source_target=face, source_candidates=candidates, E0=e0, local=local)
            write(checkpoint, row)
        results.append(row)
        if index % 100 == 0 or index == len(prepared):
            print(f"R50 {index}/{len(prepared)}", flush=True)
    write(run/"identity.json", results)


def expression(config, run):
    from .evaluation import EightBranchEvaluator, score_expression, source_crop

    prepared, baselines, repairs = load_run(run)
    identities = join_slots(prepared, read(run/"identity.json"), "identity")
    lock_stage(config, run, "expression", ("fer_weights", "fer_device", "fer_graph"), (*FILES, "identity.json"))
    unavailable = {"status": "no_frozen_source_crop", "consistent": None}
    engine, results = None, []
    for index, member in enumerate(prepared, 1):
        sample = member["sample"]
        checkpoint = run/"expression_records"/f"{sample}.json"
        identity_row = identities[sample]
        if checkpoint.is_file():
            row = read(checkpoint)
        elif identity_row["E0"]["status"] != "ok":
            row = {"sample": sample, "crop": None, **{mode: unavailable for mode in MODES}}
        else:
            if engine is None:
                engine = EightBranchEvaluator(config)
            paths = image_paths(run, member, baselines[sample], repairs[sample])
            crop = source_crop(identity_row["source_target"])
            reference = engine.predict(open_png(paths["source"], "RGB").crop(crop))
            e0 = score_expression(engine, reference, paths["E0"], crop)
            local = score_expression(engine, reference, paths["local"], crop) if repairs[sample]["coverage"] == "replaced" else e0
            row = dict(sample=sample, crop=crop, E0=e0, local=local)
            write(checkpoint, row)
        results.append(row)
        if index % 100 == 0 or index == len(prepared):
            print(f"FER {index}/{len(prepared)}", flush=True)
    write(run/"expression.json", results)


def summarize(run):
    prepared, baselines, repairs = load_run(run)
    identities = join_slots(prepared, read(run/"identity.json"), "identity")
    expressions = join_slots(prepared, read(run/"expression.json"), "expression")
    stats = {mode: dict(r50_valid=0, r50_recognized=0, fer_valid=0, fer_consistent=0, joint=0) for mode in MODES}
    rows = []
    status = Counter()
    for member in prepared:
        sample = member["sample"]
        base, local = baselines[sample], repairs[sample]
        available = base["status"] == "generated"
        if available:
            image_paths(run, member, base, local)
        row = dict(sample=sample, identity=member.get("identity"), status=base["status"], E0_path=base["image"],
                   local_path=local["image"], local_coverage=local.get("coverage"))
        status[local.get("coverage", base["status"])] += 1
        for mode in MODES:
            identity_row, fer_row = identities[sample][mode], expressions[sample][mode]
            recognized, consistent = identity_row["recognized"], fer_row["consistent"]
            joint = available and recognized is False and consistent is True
            m = stats[mode]
            m["r50_valid"] += recognized is not None
            m["r50_recognized"] += recognized is True
            m["fer_valid"] += consistent is not None
            m["fer_consistent"] += consistent is True
            m["joint"] += joint
            row.update({mode+"_r50_similarity":identity_row["similarity"], mode+"_recognized":recognized,
                        mode+"_fer_consistent":consistent, mode+"_source_expression":fer_row.get("source"),
                        mode+"_output_expression":fer_row.get("label"), mode+"_joint":joint})
        rows.append(row)

    def ratio(numerator, denominator):
        return numerator/denominator if denominator else None

    for mode in MODES:
        m = stats[mode]
        m.update(r50_rate=ratio(m["r50_recognized"],m["r50_valid"]),
                 fer_rate=ratio(m["fer_consistent"],m["fer_valid"]), joint_rate=ratio(m["joint"],len(rows)))
    result = dict(planned=len(rows), generated=sum(r["status"]=="generated" for r in rows),
                  r50_threshold=THRESHOLD, methods=stats, coverage=dict(status),
                  paired=dict(joint_gained=sum(not r["E0_joint"] and r["local_joint"] for r in rows),
                              joint_lost=sum(r["E0_joint"] and not r["local_joint"] for r in rows),
                              r50_new_recognition=sum(r["E0_recognized"] is False and r["local_recognized"] is True for r in rows),
                              r50_removed_recognition=sum(r["E0_recognized"] is True and r["local_recognized"] is False for r in rows)))

    def ledger(path):
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_artifact(run/"paired_results.csv", ledger)
    write(run/"summary.json", result)
    return result
