"""Central configuration: feature groups, modelling and business assumptions."""

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "churn"
ID_COL = "Customer_ID"

# --------------------------------------------------------------------------
# Feature groups (P1 = highest business priority, P2 = supporting variables)
# --------------------------------------------------------------------------
P1_NUM = ["eqpdays", "hnd_price", "totmrc_Mean", "mou_Mean", "change_mou"]
P1_CAT = ["hnd_webcap", "crclscod", "dualband"]
P2_NUM = ["models", "uniqsubs", "lor", "months", "avg6rev", "unan_vce_Mean", "ccrndmou_Mean"]
P2_CAT = ["refurb_new", "asl_flag"]

ALL_NUM = P1_NUM + P2_NUM
ALL_CAT = P1_CAT + P2_CAT
ALL_FEATURES = ALL_NUM + ALL_CAT

# --------------------------------------------------------------------------
# Critical value discovery (decision-tree split points, fitted on TRAIN only)
# --------------------------------------------------------------------------
CRITICAL_CANDIDATES = [
    "eqpdays", "months", "mou_Mean", "change_mou",
    "hnd_price", "totmrc_Mean", "uniqsubs",
]
TREE_MAX_LEAF_NODES = 4
TREE_MIN_SAMPLES_LEAF = 1500

# --------------------------------------------------------------------------
# Business / ROI assumptions (edit these to match your own economics)
# --------------------------------------------------------------------------
HORIZON_MONTHS = 6
GROSS_MARGIN = 0.60
COST_DEVICE = 45.0      # USD, new-device trade-in subsidy
COST_USAGE_CAP = 12.0   # USD, usage re-activation bundle + bill-cap alert (ASL)
DEFAULT_MRC = 45.0      # USD, fallback monthly recurring charge when missing

# Campaign conversion (success rate) scenarios for the sensitivity analysis
SCENARIOS = [
    ("Conservative (15% Conversion)", 0.15),
    ("Moderate / Base (25% Conversion)", 0.25),
    ("Optimistic / Upper-Bound (35% Conversion)", 0.35),
]
