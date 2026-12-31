"""Model-judge labels for the 114-claim source-check sheet, written to Excel.

These are one LLM's labels. They are not human labels, they must not be
copied into any annotator rating file, and they are not a paper result.
"""
import csv
import json
from collections import Counter
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parents[2]
HV = ROOT / "keo" / "sensemaking_QA" / "human_validation"
BLIND = HV / "ratings" / "source_check_blind.json"
ANN1 = HV / "ratings" / "source_check_annotator1.csv"
KEY = ROOT / "keo" / "sensemaking_QA" / "revision_runs" / "expert_labeled" / "expert_source_check_key.json"
OUT = Path(__file__).resolve().parent / "source_check_llm_judge_114.xlsx"

S, A = "stated", "absent"

# row: (label, confidence, reason)
LABELS = {
    1: (A, "high", "No record says engine-failure causes are systemic or that a repair is a temporary fix."),
    40: (A, "high", "No structural repair is described."),
    71: (A, "high", "Only a propeller fatigue crack is shown; no general statement about engine-issue causes."),
    2: (A, "medium", "Loose caps leading to oil loss and a crash appear, but not as a general rule; one loose filter cap only caused fluctuating pressure. 'These failures' has no clear referent."),
    16: (S, "high", "OIL FILLER CAP NOT SECURED; LOOSE OIL FILLER CAP; LOOSE OIL FILTER CAP."),
    80: (S, "high", "LOOSE GAS CAP; FUEL CAP O RINGS WORN; WRINKLES IN FUEL BLADDERS."),
    3: (A, "high", "No region, climate, or PdM content."),
    5: (A, "high", "No utilization or monitoring content."),
    64: (A, "high", "No utilization or monitoring content."),
    4: (A, "high", "Records are taxi, runup, and runway-equipment events; no traffic-level maintenance strategy."),
    8: (A, "high", "No utilization or fatigue content."),
    90: (A, "high", "No inspection-type content."),
    6: (A, "high", "General fastener rule; the records describe a cracked washer, not when replacement is needed."),
    95: (A, "high", "General rule about tightening; not in the records."),
    114: (A, "medium", "Oil-cooler line not tightened -> oil-pressure loss is stated; engine seizure is a different record."),
    7: (A, "high", "No PdM or operations-tempo content."),
    38: (A, "high", "No region or infrastructure content."),
    75: (A, "high", "No data-volume content."),
    9: (S, "medium", "Recommendation; rests on loose oil caps and a loose dipstick preceding oil loss and engine failure, which is stated. Lubrication contamination is not."),
    29: (S, "high", "Recommendation; rests on water in fuel and an improperly secured or missing fuel cap preceding failures, which is stated."),
    113: (A, "high", "No air-intake record in this text."),
    10: (S, "medium", "Mechanic failed to tighten the oil cooler line, causing oil-pressure loss. 'Often' is not stated."),
    66: (A, "high", "Anti-ice not used during a long ground run; the record reports jet-wash damage to lights, not engine degradation."),
    84: (S, "high", "WINTER BAFFLES NOT REMOVED CAUSING OIL OVERTEMP; MAINTENANCE FAILED TO FASTEN COWLING."),
    11: (S, "medium", "Oil filler cap not secured -> ran out of oil; loose oil filter cap -> fluctuating pressure."),
    23: (S, "high", "Loose gas cap; worn fuel-cap O-rings did not seal; fuel cap missing."),
    28: (A, "medium", "Caps and a burst hydraulic line appear, but no record ranks combinations by risk."),
    12: (A, "high", "General trade-off; not in the records."),
    33: (S, "high", "Record states the aircraft was returned to service after a right-engine oil-leak repair."),
    105: (A, "high", "No cost or downtime content."),
    13: (A, "high", "No fastener fatigue or loading content."),
    67: (A, "high", "Community 2's key path is Aborted -> Noticed; sea ice is not mentioned. Not an opposite statement, so absent rather than contradicted."),
    85: (A, "high", "No fastener or chemical-degradation content."),
    14: (A, "high", "No vibration or noise in the text."),
    86: (A, "medium", "Graph lists NOT DEVELOPING ENOUGH POWER and RPM LOSS, but not as warning signs and not as fluctuations."),
    101: (A, "low", "Graph links SOLID ICE IN CARBURETOR BOWL to ENGINE with an unlabeled related_to; no causal statement."),
    15: (A, "high", "No aircraft-age or lifecycle content."),
    19: (A, "high", "No service-life phase content."),
    30: (A, "high", "No aging content."),
    17: (A, "high", "No root-cause inspection content."),
    61: (A, "high", "No replacement content."),
    73: (A, "high", "Records show missed preflight checks and no annual inspection, not over-reliance on inspections."),
    18: (A, "high", "No inspection-protocol outcome stated."),
    34: (A, "medium", "Maintenance failed to fasten a cowling (human error) is stated; procedural shortcuts and material compromise are not."),
    106: (A, "high", "No torque content."),
    20: (A, "high", "No maintenance-manual content."),
    36: (A, "high", "Training recommendation; tooling, rushed procedures, and environmental controls are not stated."),
    21: (A, "high", "Recommendation with no stated basis."),
    97: (A, "medium", "Ground collision, a fence strike, beltloader and debris damage appear; 'primary causes' is not stated."),
    108: (A, "high", "No icing content in this text."),
    22: (A, "medium", "Graph links PILOT to ICING; fatigue, seal degradation, and any age relation are not stated."),
    43: (A, "high", "No early-life content."),
    59: (A, "high", "No later-life content."),
    24: (A, "high", "No fastener content."),
    49: (A, "high", "No fastener content."),
    50: (A, "high", "No fastener content."),
    25: (A, "high", "Not stated."),
    63: (S, "medium", "Unsecured oil cap with 'generally poor engine maintenance' -> crash; no dipstick, poor maintenance -> trees; known exhaust leaks, out of annual -> crash."),
    99: (S, "low", "Description of the records; they do contain maintenance lapses, operational errors, and component failures. 'Systemic' is interpretation."),
    26: (A, "high", "No 'unforeseen' characterization or long-term pattern."),
    31: (S, "high", "Beltloader damage and prop damage during taxi (ground); takeoff abort into a fence."),
    27: (S, "high", "HAD KNOWN EXHAUST SYSTEM LEAKS."),
    48: (S, "high", "PROP DAMAGE DUE TO UNKNOWN DEBRIS LEFT FROM RUNWAY MAINTENANCE."),
    103: (A, "high", "No sensor or forecasting content."),
    32: (S, "medium", "Recommendation; rests on fouled fuel-inlet screens and plugged fuel vents causing engine stoppage, which is stated."),
    35: (S, "medium", "Recommendation; rests on a deferred inspection and a missing annual inspection preceding failures, which is stated."),
    92: (S, "high", "PILOT FLEW AIRCRAFT NOT SIGNED OFF AFTER INSPECTION; PILOTS TOOK OFF BEFORE REPAIRS WERE COMPLETED."),
    37: (A, "high", "No mechanical-stress content."),
    42: (A, "high", "No fastener content."),
    102: (A, "high", "Graph links BAD OIL LEAK to ENGINE; no cause is given."),
    39: (A, "high", "No seal, gasket, or thermal-cycling content."),
    57: (A, "high", "Abstract categories not in the text."),
    81: (S, "high", "HAD KNOWN EXHAUST SYSTEM LEAKS."),
    41: (A, "high", "No replacement-effectiveness content."),
    76: (A, "high", "No damage-severity content."),
    104: (A, "high", "No repair-specification content."),
    44: (A, "high", "Vague recommendation with no stated basis."),
    58: (S, "high", "PROP DAMAGE DUE TO UNKNOWN DEBRIS LEFT FROM RUNWAY MAINTENANCE."),
    112: (S, "high", "ELEVATOR TRIM INSPECTION PANEL TAMPERED WITH, LOOSE."),
    45: (A, "high", "No harsh-conditions content."),
    79: (A, "high", "No cumulative-stress content."),
    109: (A, "high", "No repeated-repair content."),
    46: (A, "high", "No fuel-mixture content."),
    70: (S, "medium", "ROUGH ENGINE. POWER LOSS ... FOUND WATER IN FUEL."),
    89: (S, "high", "ROUGH ENGINE ON RUNUP ... EXHAUST VALVE STUCK OPEN."),
    47: (A, "high", "No visual-inspection content."),
    88: (A, "high", "Abstract claim not in the text."),
    51: (A, "high", "No handover content."),
    87: (A, "high", "No digital-platform content."),
    98: (A, "high", "No feedback content."),
    52: (A, "high", "No gasket or torque content."),
    60: (A, "high", "No gasket-material content."),
    74: (A, "high", "No vibration or gasket content."),
    53: (A, "high", "No loading or icing content in this text."),
    68: (A, "high", "No data-stream content."),
    100: (A, "medium", "Graph says DAMAGED relates to FLOATS and LONGERON; wear, corrosion, and fatigue are not stated."),
    54: (S, "medium", "Jet fuel and automotive fuel before rough running; never sumped drains; primer unlocked."),
    62: (S, "medium", "Water, water and ice, and automotive-grade fuel precede rough running. Dirt is only a dirty fuel can before a power loss."),
    65: (S, "high", "ROUGH ENGINE ... HAD BEEN IN STORAGE. RUST, VARNISH IN FUEL; RUSTED CARB HEAT MUFF."),
    55: (A, "high", "No tightening-versus-replacement content."),
    82: (A, "high", "No tightening content."),
    111: (A, "high", "No service-life content."),
    56: (A, "low", "Recommendation; a deferred inspection before an engine stall is stated, but tracking and safety margins are not."),
    83: (A, "high", "No operator comparison."),
    96: (A, "high", "No operator or culture content."),
    69: (A, "high", "No traffic-level content."),
    72: (A, "high", "No staffing content."),
    91: (A, "high", "No inspection-frequency content."),
    77: (A, "high", "No thermal-cycling content."),
    78: (A, "high", "Oil caps not locked down is not torque during assembly, and no gasket is named."),
    107: (A, "high", "No vibration content."),
    93: (A, "low", "Fuel-filter contamination and a leaking fuel cap appear; 'high-risk area' is not stated."),
    94: (A, "high", "Abstract claim not in the text."),
    110: (A, "high", "No environmental-extremes content."),
}


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    blind = json.loads(BLIND.read_text())["items"]
    key = {r["row"]: r for r in json.loads(KEY.read_text())["rows"]}
    with ANN1.open() as f:
        ann1 = {int(r["row"]): r["label"].strip() for r in csv.DictReader(f) if r["label"].strip()}
    assert sorted(LABELS) == sorted(it["row"] for it in blind) == list(range(1, 115))

    wb = Workbook()
    ws = wb.active
    ws.title = "LLM judge labels"
    head = ["row", "arm", "question", "claim", "llm_label", "confidence", "reason",
            "haiku_label", "agrees_haiku", "annotator1_label", "agrees_annotator1", "given_text"]
    ws.append(head)
    rows = []
    for it in sorted(blind, key=lambda x: x["row"]):
        r = it["row"]
        lab, conf, why = LABELS[r]
        arm, hk = key[r]["arm"], key[r]["haiku"]
        a1 = ann1.get(r, "")
        rows.append((r, arm, lab, hk, a1))
        ws.append([r, arm, it["question"], it["claim"], lab, conf, why, hk,
                   "yes" if lab == hk else "no", a1,
                   ("yes" if lab == a1 else "no") if a1 else "", it["given_text"]])
    widths = [6, 8, 40, 50, 11, 11, 60, 12, 12, 16, 16, 80]
    for col, w in zip("ABCDEFGHIJKL", widths):
        ws.column_dimensions[col].width = w
    for cell in ws[1]:
        cell.font = Font(bold=True)
    fills = {S: "C6EFCE", A: "FFEB9C", "contradicted": "FFC7CE"}
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        row[4].fill = PatternFill("solid", fgColor=fills[row[4].value])
    ws.freeze_panes = "A2"

    sm = wb.create_sheet("Summary")
    sm.append(["Model-judge labels. Not human labels, not Annotator 2, not a paper result."])
    sm.append([])
    sm.append(["arm", "claims", "llm stated", "llm absent", "llm contradicted", "llm stated rate",
               "haiku stated", "haiku stated rate"])
    for arm in ("graph", "chunks"):
        sub = [x for x in rows if x[1] == arm]
        c, h = Counter(x[2] for x in sub), Counter(x[3] for x in sub)
        sm.append([arm, len(sub), c[S], c[A], c["contradicted"], round(c[S] / len(sub), 3),
                   h[S], round(h[S] / len(sub), 3)])
    llm, hk = [x[2] for x in rows], [x[3] for x in rows]
    sm.append([])
    sm.append(["agreement with Haiku", f"{sum(a == b for a, b in zip(llm, hk))}/114",
               "kappa", round(kappa(llm, hk), 3)])
    pairs = [(x[2], x[4]) for x in rows if x[4]]
    sm.append(["agreement with Annotator 1", f"{sum(a == b for a, b in pairs)}/{len(pairs)}",
               "kappa", round(kappa(*zip(*pairs)), 3) if pairs else ""])
    sm.append([])
    sm.append(["Rates here are over all claims in the sheet, including recommendations."])
    for col, w in zip("ABCDEFGH", [28, 10, 12, 12, 16, 16, 14, 16]):
        sm.column_dimensions[col].width = w

    wb.save(OUT)
    print(OUT)
    for line in sm.iter_rows(values_only=True):
        if any(v not in (None, "") for v in line):
            print(line)


if __name__ == "__main__":
    main()
