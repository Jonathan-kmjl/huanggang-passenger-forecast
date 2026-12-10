"""Port ids shared by the daily CSV, the queue JSON, and the models."""

from datetime import date

# New Huanggang joint-inspection building opened 2026-10-12 06:30.
# Freight clearance at Huanggang ended 2025-12-21.
NEW_HUANGGANG = date(2026, 10, 12)
FREIGHT_ENDED = date(2025, 12, 21)
# Quarantine-free land-border reopening. Earlier rows are mostly zeros.
TRAIN_START = date(2023, 2, 6)
# Anchor for the Heung Yuen Wai ramp prior. The CSV is non-zero earlier;
# this date is the post-COVID reopening, which is the comparable level shift.
HYW_REOPEN = date(2023, 2, 6)

# Lok Ma Chau and Huanggang are the same crossing. On 2026-10-12 the CSV
# has both names. ETL sums them into one port-day.
NAME_TO_PORT = {
    "Lok Ma Chau": "huanggang",
    "Huanggang": "huanggang",
    "Lok Ma Chau Spur Line": "futian",
    "Lo Wu": "lo_wu",
    "Shenzhen Bay": "shenzhen_bay",
    "Heung Yuen Wai": "heung_yuen_wai",
    "Man Kam To": "man_kam_to",
}

# Sha Tau Kok stays in the crosswalk for the queue feed, but every daily
# total in this download is 0, so it is not in the training pool.
QUEUE_TO_PORT = {
    "HGP": "huanggang",
    "LMC": "huanggang",
    "LSC": "futian",
    "LWS": "lo_wu",
    "SBC": "shenzhen_bay",
    "HYW": "heung_yuen_wai",
    "MKT": "man_kam_to",
    "STK": "sha_tau_kok",
    "HZM": "hzmb",
}

# Shenzhen land border only. XRL and HZMB are other corridors.
SZ_LAND = [
    "huanggang",
    "futian",
    "lo_wu",
    "shenzhen_bay",
    "heung_yuen_wai",
    "man_kam_to",
]

# open_min / close_min are local minutes from midnight. close_min is exclusive.
# 24*60 means the port does not close at night. Hours are the published passenger
# windows, not a column in the CSV.
PORT_ATTR = {
    "huanggang": {"is_24_hour": 1, "has_direct_mtr": 0, "open_min": 0, "close_min": 24 * 60},
    "futian": {"is_24_hour": 0, "has_direct_mtr": 1, "open_min": 6 * 60 + 30, "close_min": 22 * 60 + 30},
    "lo_wu": {"is_24_hour": 0, "has_direct_mtr": 1, "open_min": 6 * 60 + 30, "close_min": 24 * 60},
    "shenzhen_bay": {"is_24_hour": 0, "has_direct_mtr": 0, "open_min": 6 * 60 + 30, "close_min": 24 * 60},
    "heung_yuen_wai": {"is_24_hour": 0, "has_direct_mtr": 0, "open_min": 7 * 60, "close_min": 22 * 60},
    "man_kam_to": {"is_24_hour": 0, "has_direct_mtr": 0, "open_min": 7 * 60, "close_min": 22 * 60},
    "sha_tau_kok": {"is_24_hour": 0, "has_direct_mtr": 0, "open_min": 7 * 60, "close_min": 22 * 60},
    "hzmb": {"is_24_hour": 0, "has_direct_mtr": 0, "open_min": 6 * 60 + 30, "close_min": 24 * 60},
}

TD_MONTHLY_CODE = {
    "huanggang": "LMC",
    "futian": "LMCSL",
    "lo_wu": "LWT",
    "shenzhen_bay": "SZB",
    "heung_yuen_wai": "HYW",
    "man_kam_to": "MKT",
}

STATUS = {
    0: "Normal",
    1: "Busy",
    2: "Very Busy",
    4: "Maintenance",
    99: "Non Service Hours",
}

# Resident thresholds differ from visitor thresholds. Same codes.
# 0 Normal, 1 Busy, 2 Very Busy. 4 and 99 are not classes.
TRAIN_STATUS = (0, 1, 2)

COMPARE_PORTS = ("huanggang", "futian", "shenzhen_bay")

# Default forecast horizon (days). Direct multi-horizon models are trained for h=1..3.
DEFAULT_HORIZON = 3
DIRECT_HORIZONS = (1, 2, 3)

# Sample weight for dates on or after the new building. Knob, not a fitted value.
NEW_REGIME_WEIGHT = 3.0

SZ_DATASETS = {
    "daily_avg_clearance": ("29200_51400040", "出入境日均通關人數"),
    "inbound_passengers_ytd": ("29200_51400042", "陸路口岸入境旅客當年累計"),
    "inbound_trucks_weekly": ("29200_51400039", "陸路口岸自然週日均入境貨車量"),
    "port_vehicles": ("29200_51400002", "深圳口岸出入境車輛"),
}

QUEUE_RESIDENT_URL = "https://secure1.info.gov.hk/immd/mobileapps/2bb9ae17/data/CPQueueTimeR.json"
QUEUE_VISITOR_URL = "https://secure1.info.gov.hk/immd/mobileapps/2bb9ae17/data/CPQueueTimeV.json"

DAILY_FEATURES = [
    "port_id",
    "dow",
    "month",
    "is_weekend",
    "is_friday",
    "is_sunday",
    "is_24_hour",
    "has_direct_mtr",
    "is_new_huanggang",
    "days_since_new_port_open",
    "clearance_mode",
    "is_huanggang_freight_ended",
    "is_hk_holiday",
    "is_cn_holiday",
    "is_hk_holiday_eve",
    "is_cn_holiday_eve",
    "is_hk_holiday_next",
    "is_cn_holiday_next",
    "is_hk_block_first_day",
    "is_hk_long_weekend_last_day",
    "is_cn_golden_week",
    "hk_out_in_ratio_7d",
    "rain_mm",
    "temp_c",
    "tc_signal_max",
    "rain_mm_lag1",
    "temp_c_lag1",
    "tc_signal_max_lag1",
    "cny_hkd_lag1",
    "cny_hkd_chg30",
    "lmc_vehicles_lag1",
    "lmc_vehicle_code_1_lag1",
    "lmc_shuttle_pax_lag1",
    "hyw_reopen_ramp_prior",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "roll7_mean",
    "roll28_mean",
    "dow_roll4_mean",
    "lag_1_over_lag_7",
    "roll7_over_roll28",
    "land_total_lag1",
    "land_total_lag7",
    "port_share_lag1",
    "port_share_lag7",
    "lo_wu_lag7",
    "futian_lag7",
    "shenzhen_bay_lag7",
    "huanggang_lag7",
    "lo_wu_lag1",
    "futian_lag1",
    "shenzhen_bay_lag1",
]

LAND_FEATURES = [
    "dow",
    "month",
    "is_weekend",
    "is_friday",
    "is_sunday",
    "is_hk_holiday",
    "is_cn_holiday",
    "is_hk_holiday_eve",
    "is_cn_holiday_eve",
    "is_hk_holiday_next",
    "is_cn_holiday_next",
    "is_hk_block_first_day",
    "is_hk_long_weekend_last_day",
    "is_cn_golden_week",
    "rain_mm",
    "temp_c",
    "tc_signal_max",
    "rain_mm_lag1",
    "temp_c_lag1",
    "tc_signal_max_lag1",
    "cny_hkd_lag1",
    "cny_hkd_chg30",
    "lmc_vehicles_lag1",
    "lmc_vehicle_code_1_lag1",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "roll7_mean",
    "roll28_mean",
    "dow_roll4_mean",
    "lag_1_over_lag_7",
    "roll7_over_roll28",
]

QUEUE_FEATURES = [
    "port_id",
    "traveler_group",
    "direction",
    "hour",
    "minute",
    "dow",
    "is_weekend",
    "is_friday",
    "is_sunday",
    "is_hk_holiday",
    "is_cn_holiday",
    "is_new_huanggang",
    "lsc_closed",
    "lws_closed",
    "only_huanggang_open",
    "spillover_window",
    "minutes_until_lsc_close",
    "minutes_until_lws_close",
    "status_lag1",
]

CAT_DAILY = ["port_id", "clearance_mode"]
CAT_QUEUE = ["port_id", "traveler_group", "direction"]
