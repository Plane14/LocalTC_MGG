"""Per-type indicative performance figures used to refine the autonomous class table.

Adapted from MeridianATC's perftable, whose rows were read from the EUROCONTROL Aircraft
Performance Database for the types the sim fleets carry. Indicative only; the aircraft's own
simulator/package numbers still win where LocalTC can read them.
"""

from __future__ import annotations

from dataclasses import dataclass

KNOTS_TO_MS = 0.514444

@dataclass(frozen=True)
class TypePerf:
    v2_kt: float = 0.0
    takeoff_m: float = 0.0
    climb_ias_kt: float = 0.0
    climb_roc_fpm: float = 0.0
    climb150_ias_kt: float = 0.0
    cruise_tas_kt: float = 0.0
    ceiling_ft: float = 0.0
    cruise_ft: float = 0.0
    range_nm: float = 0.0
    descent_rod_fpm: float = 0.0
    approach_ias_kt: float = 0.0
    vat_kt: float = 0.0
    # The flown numbers (POH/card-sourced) where the type has them: cruise as an indicated schedule (the tas field
    # stays true airspeed), threshold/go-around speeds, the bank and load-factor envelope, and the flap settings as
    # the aircraft's own detents count them.
    cruise_ias_kt: float = 0.0
    touchdown_kt: float = 0.0
    goaround_kt: float = 0.0
    max_bank_deg: float = 0.0
    pos_g: float = 0.0
    neg_g: float = 0.0
    takeoff_flap_detent: float = -1.0
    landing_flap_detent: float = -1.0

TABLE: dict[str, TypePerf] = {
    'A320': TypePerf(v2_kt=135, takeoff_m=2190, climb_ias_kt=180, climb_roc_fpm=1800, climb150_ias_kt=290, cruise_tas_kt=450, cruise_ias_kt=230, ceiling_ft=39000, cruise_ft=36000, range_nm=2700, descent_rod_fpm=1500, approach_ias_kt=250, vat_kt=140, touchdown_kt=135, goaround_kt=150, max_bank_deg=25, takeoff_flap_detent=2, landing_flap_detent=4),
    'A321': TypePerf(v2_kt=135, takeoff_m=2210, climb_ias_kt=180, climb_roc_fpm=1800, climb150_ias_kt=290, cruise_tas_kt=450, cruise_ias_kt=230, ceiling_ft=41000, cruise_ft=35000, range_nm=2350, descent_rod_fpm=1500, approach_ias_kt=225, vat_kt=140, touchdown_kt=135, goaround_kt=150, max_bank_deg=25, takeoff_flap_detent=2, landing_flap_detent=4),
    'A319': TypePerf(v2_kt=135, takeoff_m=1750, climb_ias_kt=180, climb_roc_fpm=1800, climb150_ias_kt=290, cruise_tas_kt=450, cruise_ias_kt=230, ceiling_ft=39000, cruise_ft=37000, range_nm=1800, descent_rod_fpm=1500, approach_ias_kt=230, vat_kt=140, touchdown_kt=135, goaround_kt=150, max_bank_deg=25, takeoff_flap_detent=2, landing_flap_detent=4),
    'B738': TypePerf(v2_kt=145, takeoff_m=2300, climb_ias_kt=220, climb_roc_fpm=2000, climb150_ias_kt=290, cruise_tas_kt=460, cruise_ias_kt=245, ceiling_ft=41000, cruise_ft=37000, range_nm=2935, descent_rod_fpm=1600, approach_ias_kt=250, vat_kt=145, touchdown_kt=140, goaround_kt=155, max_bank_deg=25, takeoff_flap_detent=1, landing_flap_detent=3),
    'B38M': TypePerf(v2_kt=145, takeoff_m=2500, climb_ias_kt=220, climb_roc_fpm=2000, climb150_ias_kt=290, cruise_tas_kt=453, cruise_ias_kt=245, ceiling_ft=41000, cruise_ft=37000, range_nm=3550, descent_rod_fpm=1600, approach_ias_kt=250, vat_kt=145, touchdown_kt=140, goaround_kt=155, max_bank_deg=25, takeoff_flap_detent=1, landing_flap_detent=3),
    'B37M': TypePerf(v2_kt=145, takeoff_m=2100, climb_ias_kt=220, climb_roc_fpm=2000, climb150_ias_kt=290, cruise_tas_kt=453, cruise_ias_kt=245, ceiling_ft=41000, cruise_ft=37000, range_nm=3850, descent_rod_fpm=1600, approach_ias_kt=250, vat_kt=145, touchdown_kt=140, goaround_kt=155, max_bank_deg=25, takeoff_flap_detent=1, landing_flap_detent=3),
    'A20N': TypePerf(v2_kt=135, takeoff_m=1951, climb_ias_kt=180, climb_roc_fpm=1800, climb150_ias_kt=290, cruise_tas_kt=450, cruise_ias_kt=230, ceiling_ft=39000, cruise_ft=37000, range_nm=3500, descent_rod_fpm=1500, approach_ias_kt=250, vat_kt=140, touchdown_kt=135, goaround_kt=150, max_bank_deg=25, takeoff_flap_detent=2, landing_flap_detent=4),
    'A21N': TypePerf(v2_kt=135, takeoff_m=2150, climb_ias_kt=180, climb_roc_fpm=1800, climb150_ias_kt=290, cruise_tas_kt=450, cruise_ias_kt=230, ceiling_ft=39000, cruise_ft=35000, range_nm=4000, descent_rod_fpm=1500, approach_ias_kt=250, vat_kt=140, touchdown_kt=135, goaround_kt=150, max_bank_deg=25, takeoff_flap_detent=2, landing_flap_detent=4),
    'E190': TypePerf(v2_kt=135, takeoff_m=2056, climb_ias_kt=200, climb_roc_fpm=2000, climb150_ias_kt=300, cruise_tas_kt=460, cruise_ias_kt=240, ceiling_ft=41000, cruise_ft=35000, range_nm=2400, descent_rod_fpm=1600, approach_ias_kt=230, vat_kt=135, touchdown_kt=128, goaround_kt=145, max_bank_deg=25, takeoff_flap_detent=2, landing_flap_detent=5),
    'E195': TypePerf(v2_kt=135, takeoff_m=2280, climb_ias_kt=200, climb_roc_fpm=2000, climb150_ias_kt=300, cruise_tas_kt=447, cruise_ias_kt=240, ceiling_ft=41000, cruise_ft=35000, range_nm=2300, descent_rod_fpm=1600, approach_ias_kt=230, vat_kt=135, touchdown_kt=128, goaround_kt=145, max_bank_deg=25, takeoff_flap_detent=2, landing_flap_detent=5),
    'E75L': TypePerf(v2_kt=138, takeoff_m=1644, climb_ias_kt=190, climb_roc_fpm=3400, climb150_ias_kt=300, cruise_tas_kt=460, ceiling_ft=41000, cruise_ft=36000, range_nm=2100, descent_rod_fpm=2600, approach_ias_kt=250, vat_kt=130),
    'CRJ9': TypePerf(v2_kt=140, takeoff_m=1770, climb_ias_kt=165, climb_roc_fpm=2500, climb150_ias_kt=290, cruise_tas_kt=450, ceiling_ft=41000, cruise_ft=34000, range_nm=1550, descent_rod_fpm=3500, approach_ias_kt=250, vat_kt=135),
    'AT76': TypePerf(v2_kt=115, takeoff_m=1500, climb_ias_kt=145, climb_roc_fpm=1300, climb150_ias_kt=210, cruise_tas_kt=275, cruise_ias_kt=185, ceiling_ft=25000, cruise_ft=21000, range_nm=1500, descent_rod_fpm=1000, approach_ias_kt=200, vat_kt=118, touchdown_kt=108, goaround_kt=125, max_bank_deg=25, takeoff_flap_detent=1, landing_flap_detent=3),
    'DH8D': TypePerf(v2_kt=115, takeoff_m=1300, climb_ias_kt=150, climb_roc_fpm=3500, climb150_ias_kt=210, cruise_tas_kt=360, ceiling_ft=25000, cruise_ft=23000, range_nm=1300, descent_rod_fpm=1500, approach_ias_kt=245, vat_kt=121),
    'B77W': TypePerf(v2_kt=160, takeoff_m=3000, climb_ias_kt=230, climb_roc_fpm=1800, climb150_ias_kt=300, cruise_tas_kt=490, cruise_ias_kt=250, ceiling_ft=43000, cruise_ft=35000, range_nm=7930, descent_rod_fpm=1400, approach_ias_kt=240, vat_kt=155, touchdown_kt=148, goaround_kt=165, max_bank_deg=25, takeoff_flap_detent=1, landing_flap_detent=3),
    'A359': TypePerf(v2_kt=158, takeoff_m=2600, climb_ias_kt=220, climb_roc_fpm=3000, climb150_ias_kt=300, cruise_tas_kt=490, ceiling_ft=43000, cruise_ft=35000, range_nm=8100, descent_rod_fpm=3000, approach_ias_kt=240, vat_kt=140),
    'B789': TypePerf(v2_kt=165, takeoff_m=2800, climb_ias_kt=190, climb_roc_fpm=2700, climb150_ias_kt=290, cruise_tas_kt=490, ceiling_ft=43000, cruise_ft=35000, range_nm=7565, descent_rod_fpm=2500, approach_ias_kt=240, vat_kt=150),
    'A333': TypePerf(v2_kt=155, takeoff_m=2300, climb_ias_kt=230, climb_roc_fpm=2200, climb150_ias_kt=290, cruise_tas_kt=475, cruise_ias_kt=245, ceiling_ft=41000, cruise_ft=33000, range_nm=5650, descent_rod_fpm=1800, approach_ias_kt=220, vat_kt=150, touchdown_kt=140, goaround_kt=160, max_bank_deg=25, pos_g=2.5, neg_g=-1.0, takeoff_flap_detent=1, landing_flap_detent=4),
    'B78X': TypePerf(v2_kt=180, takeoff_m=2800, climb_ias_kt=190, climb_roc_fpm=2700, climb150_ias_kt=290, cruise_tas_kt=488, ceiling_ft=41000, cruise_ft=35000, range_nm=6430, descent_rod_fpm=2500, approach_ias_kt=240, vat_kt=150),
    'A388': TypePerf(v2_kt=162, takeoff_m=2970, climb_ias_kt=190, climb_roc_fpm=1500, climb150_ias_kt=320, cruise_tas_kt=488, ceiling_ft=43000, cruise_ft=35000, range_nm=8000, descent_rod_fpm=2000, approach_ias_kt=250, vat_kt=140),
    'B763': TypePerf(v2_kt=160, takeoff_m=2900, climb_ias_kt=190, climb_roc_fpm=3000, climb150_ias_kt=290, cruise_tas_kt=460, ceiling_ft=45000, cruise_ft=33000, range_nm=6105, descent_rod_fpm=3000, approach_ias_kt=230, vat_kt=140),
    'B77L': TypePerf(v2_kt=168, takeoff_m=2970, climb_ias_kt=175, climb_roc_fpm=2500, climb150_ias_kt=280, cruise_tas_kt=490, ceiling_ft=43100, cruise_ft=35000, range_nm=9380, descent_rod_fpm=3000, approach_ias_kt=210, vat_kt=140),
    'A306': TypePerf(v2_kt=160, takeoff_m=2240, climb_ias_kt=190, climb_roc_fpm=3000, climb150_ias_kt=290, cruise_tas_kt=470, ceiling_ft=37000, cruise_ft=31000, range_nm=4150, descent_rod_fpm=2000, approach_ias_kt=240, vat_kt=139),
    'B752': TypePerf(v2_kt=145, takeoff_m=1900, climb_ias_kt=175, climb_roc_fpm=3500, climb150_ias_kt=300, cruise_tas_kt=470, ceiling_ft=42000, cruise_ft=35000, range_nm=3900, descent_rod_fpm=3500, approach_ias_kt=220, vat_kt=130),
    'B753': TypePerf(v2_kt=150, takeoff_m=2400, climb_ias_kt=175, climb_roc_fpm=3000, climb150_ias_kt=300, cruise_tas_kt=470, ceiling_ft=42000, cruise_ft=35000, range_nm=3400, descent_rod_fpm=3000, approach_ias_kt=230, vat_kt=137),
    'B788': TypePerf(v2_kt=160, takeoff_m=2600, climb_ias_kt=190, climb_roc_fpm=2600, climb150_ias_kt=290, cruise_tas_kt=490, ceiling_ft=43000, cruise_ft=35000, range_nm=7300, descent_rod_fpm=2500, approach_ias_kt=240, vat_kt=145),
    'C172': TypePerf(v2_kt=60, takeoff_m=300, climb_ias_kt=74, climb_roc_fpm=700, cruise_tas_kt=115, cruise_ias_kt=105, ceiling_ft=13000, cruise_ft=6000, range_nm=430, descent_rod_fpm=500, approach_ias_kt=110, vat_kt=60, touchdown_kt=55, goaround_kt=70, max_bank_deg=30, takeoff_flap_detent=1, landing_flap_detent=3),
    'C152': TypePerf(v2_kt=60, takeoff_m=220, climb_ias_kt=85, climb_roc_fpm=500, cruise_tas_kt=100, ceiling_ft=14700, cruise_ft=4500, range_nm=315, descent_rod_fpm=500, approach_ias_kt=80, vat_kt=55),
    'C182': TypePerf(v2_kt=65, takeoff_m=200, climb_ias_kt=80, climb_roc_fpm=500, climb150_ias_kt=85, cruise_tas_kt=140, ceiling_ft=18000, cruise_ft=8000, range_nm=550, descent_rod_fpm=500, approach_ias_kt=110, vat_kt=65),
    'P28A': TypePerf(v2_kt=65, takeoff_m=300, climb_ias_kt=80, climb_roc_fpm=700, cruise_tas_kt=110, ceiling_ft=12000, cruise_ft=6000, range_nm=500, descent_rod_fpm=500, approach_ias_kt=110, vat_kt=65),
    'DA40': TypePerf(v2_kt=73, takeoff_m=305, climb_ias_kt=75, climb_roc_fpm=700, climb150_ias_kt=90, cruise_tas_kt=130, ceiling_ft=16000, cruise_ft=8000, range_nm=830, descent_rod_fpm=800, approach_ias_kt=120, vat_kt=70),
    'SR22': TypePerf(v2_kt=78, takeoff_m=462, climb_ias_kt=101, climb_roc_fpm=1200, climb150_ias_kt=110, cruise_tas_kt=180, cruise_ias_kt=175, ceiling_ft=17500, cruise_ft=10000, range_nm=1049, descent_rod_fpm=900, approach_ias_kt=120, vat_kt=80, touchdown_kt=70, goaround_kt=90, max_bank_deg=30, pos_g=3.8, neg_g=-1.5, landing_flap_detent=4),
    'BE36': TypePerf(v2_kt=75, takeoff_m=350, climb_ias_kt=95, climb_roc_fpm=500, climb150_ias_kt=95, cruise_tas_kt=160, ceiling_ft=18000, cruise_ft=8000, range_nm=850, descent_rod_fpm=500, approach_ias_kt=120, vat_kt=70),
    'TB20': TypePerf(v2_kt=80, takeoff_m=450, climb_ias_kt=95, climb_roc_fpm=1200, climb150_ias_kt=110, cruise_tas_kt=160, ceiling_ft=20000, cruise_ft=10000, range_nm=850, descent_rod_fpm=800, approach_ias_kt=120, vat_kt=75),
    'DR40': TypePerf(takeoff_m=350, climb_ias_kt=100, climb_roc_fpm=800, climb150_ias_kt=110, cruise_tas_kt=140, ceiling_ft=15000, cruise_ft=6000, range_nm=450, descent_rod_fpm=500, approach_ias_kt=140, vat_kt=65),
    'DA42': TypePerf(v2_kt=85, takeoff_m=733, climb_ias_kt=140, climb_roc_fpm=1700, climb150_ias_kt=160, cruise_tas_kt=180, ceiling_ft=18000, cruise_ft=10000, range_nm=1061, descent_rod_fpm=1500, approach_ias_kt=120, vat_kt=75),
    'PA34': TypePerf(v2_kt=80, takeoff_m=300, climb_ias_kt=110, climb_roc_fpm=1300, climb150_ias_kt=140, cruise_tas_kt=160, ceiling_ft=19000, cruise_ft=9000, range_nm=980, descent_rod_fpm=800, approach_ias_kt=140, vat_kt=80),
    'BE58': TypePerf(v2_kt=90, takeoff_m=700, climb_ias_kt=105, climb_roc_fpm=1700, climb150_ias_kt=130, cruise_tas_kt=185, cruise_ias_kt=185, ceiling_ft=20000, cruise_ft=9000, range_nm=1000, descent_rod_fpm=800, approach_ias_kt=140, vat_kt=95, touchdown_kt=80, goaround_kt=105, max_bank_deg=30, pos_g=3.8, neg_g=-1.5, takeoff_flap_detent=2, landing_flap_detent=4),
    'C25A': TypePerf(v2_kt=120, takeoff_m=1024, climb_ias_kt=145, climb_roc_fpm=3500, climb150_ias_kt=230, cruise_tas_kt=418, ceiling_ft=41000, cruise_ft=37000, range_nm=1781, descent_rod_fpm=2000, approach_ias_kt=220, vat_kt=110),
    'C56X': TypePerf(v2_kt=115, takeoff_m=1055, climb_ias_kt=145, climb_roc_fpm=2500, climb150_ias_kt=270, cruise_tas_kt=430, ceiling_ft=45000, cruise_ft=41000, range_nm=2000, descent_rod_fpm=3000, approach_ias_kt=210, vat_kt=117),
    'PC12': TypePerf(v2_kt=85, takeoff_m=600, climb_ias_kt=115, climb_roc_fpm=1600, climb150_ias_kt=130, cruise_tas_kt=270, cruise_ias_kt=170, ceiling_ft=30000, cruise_ft=26000, range_nm=2000, descent_rod_fpm=1100, approach_ias_kt=180, vat_kt=88, touchdown_kt=82, goaround_kt=95, max_bank_deg=25, takeoff_flap_detent=1, landing_flap_detent=3),
    'CONC': TypePerf(v2_kt=215, takeoff_m=2900, climb_ias_kt=400, climb_roc_fpm=3000, climb150_ias_kt=400, cruise_tas_kt=1170, cruise_ias_kt=400, ceiling_ft=60000, cruise_ft=51000, range_nm=3900, descent_rod_fpm=2500, approach_ias_kt=190, vat_kt=180, touchdown_kt=170, goaround_kt=190, max_bank_deg=25, pos_g=3.0, neg_g=-2.0, takeoff_flap_detent=1, landing_flap_detent=3),
    'B2707': TypePerf(v2_kt=210, takeoff_m=3000, climb_ias_kt=420, climb_roc_fpm=4500, climb150_ias_kt=420, cruise_tas_kt=1560, ceiling_ft=73000, cruise_ft=64000, range_nm=3900, descent_rod_fpm=4000, approach_ias_kt=190, vat_kt=170),
    'TBM9': TypePerf(v2_kt=110, takeoff_m=870, climb_ias_kt=160, climb_roc_fpm=2400, climb150_ias_kt=180, cruise_tas_kt=300, ceiling_ft=31000, cruise_ft=28000, range_nm=1520, descent_rod_fpm=1500, approach_ias_kt=160, vat_kt=85),
    'BE9L': TypePerf(v2_kt=95, takeoff_m=785, climb_ias_kt=140, climb_roc_fpm=1955, climb150_ias_kt=160, cruise_tas_kt=246, cruise_ias_kt=210, ceiling_ft=30000, cruise_ft=24000, range_nm=1000, descent_rod_fpm=1200, approach_ias_kt=150, vat_kt=100, touchdown_kt=85, goaround_kt=100, max_bank_deg=25, pos_g=3.2, neg_g=-1.3, takeoff_flap_detent=1, landing_flap_detent=4),
    'B350': TypePerf(v2_kt=112, takeoff_m=1005, climb_ias_kt=160, climb_roc_fpm=2700, climb150_ias_kt=170, cruise_tas_kt=312, ceiling_ft=35000, cruise_ft=28000, range_nm=1800, descent_rod_fpm=1500, approach_ias_kt=160, vat_kt=104),
    'C208': TypePerf(v2_kt=70, takeoff_m=625, climb_ias_kt=90, climb_roc_fpm=900, cruise_tas_kt=186, cruise_ias_kt=140, ceiling_ft=25000, cruise_ft=12000, range_nm=1070, descent_rod_fpm=700, approach_ias_kt=120, vat_kt=75, touchdown_kt=70, goaround_kt=80, max_bank_deg=25, takeoff_flap_detent=1, landing_flap_detent=3),
    'DHC2': TypePerf(v2_kt=62, takeoff_m=310, climb_ias_kt=75, climb_roc_fpm=1020, cruise_tas_kt=125, ceiling_ft=18000, cruise_ft=6000, range_nm=455, descent_rod_fpm=600, approach_ias_kt=90, vat_kt=60),
    'DHC6': TypePerf(v2_kt=78, takeoff_m=366, climb_ias_kt=100, climb_roc_fpm=1600, cruise_tas_kt=182, ceiling_ft=25000, cruise_ft=10000, range_nm=775, descent_rod_fpm=1000, approach_ias_kt=120, vat_kt=74),
    'DC3': TypePerf(v2_kt=84, takeoff_m=760, climb_ias_kt=105, climb_roc_fpm=1100, cruise_tas_kt=160, ceiling_ft=23000, cruise_ft=10000, range_nm=1300, descent_rod_fpm=800, approach_ias_kt=110, vat_kt=80),
    'SF50': TypePerf(v2_kt=95, takeoff_m=972, climb_ias_kt=160, climb_roc_fpm=1800, climb150_ias_kt=190, cruise_tas_kt=305, cruise_ias_kt=240, ceiling_ft=31000, cruise_ft=28000, range_nm=1000, descent_rod_fpm=1500, approach_ias_kt=160, vat_kt=95, touchdown_kt=87, goaround_kt=120, max_bank_deg=25, pos_g=3.6, neg_g=-1.4, landing_flap_detent=4),
    'C750': TypePerf(v2_kt=150, takeoff_m=1565, climb_ias_kt=270, climb_roc_fpm=3650, climb150_ias_kt=300, cruise_tas_kt=525, cruise_ias_kt=250, ceiling_ft=51000, cruise_ft=43000, range_nm=3215, descent_rod_fpm=2500, approach_ias_kt=200, vat_kt=132, touchdown_kt=125, goaround_kt=150, max_bank_deg=25, pos_g=2.5, neg_g=-1.0, takeoff_flap_detent=1, landing_flap_detent=4),
    'MD82': TypePerf(v2_kt=135, takeoff_m=2280, climb_ias_kt=230, climb_roc_fpm=2500, climb150_ias_kt=300, cruise_tas_kt=440, cruise_ias_kt=240, ceiling_ft=37000, cruise_ft=33000, range_nm=2050, descent_rod_fpm=1800, approach_ias_kt=210, vat_kt=137, touchdown_kt=130, goaround_kt=145, max_bank_deg=25, pos_g=2.5, neg_g=-1.0, takeoff_flap_detent=1, landing_flap_detent=4),
    'B744': TypePerf(v2_kt=175, takeoff_m=3018, climb_ias_kt=240, climb_roc_fpm=2000, climb150_ias_kt=320, cruise_tas_kt=493, cruise_ias_kt=250, ceiling_ft=45100, cruise_ft=35000, range_nm=7260, descent_rod_fpm=1800, approach_ias_kt=230, vat_kt=140, touchdown_kt=130, goaround_kt=150, max_bank_deg=25, pos_g=2.5, neg_g=-1.0, takeoff_flap_detent=1, landing_flap_detent=4),
    'B748': TypePerf(v2_kt=182, takeoff_m=3100, climb_ias_kt=250, climb_roc_fpm=2300, climb150_ias_kt=320, cruise_tas_kt=495, ceiling_ft=43100, cruise_ft=35000, range_nm=7730, descent_rod_fpm=2500, approach_ias_kt=230, vat_kt=148),
    'DA62': TypePerf(v2_kt=81, takeoff_m=440, climb_ias_kt=105, climb_roc_fpm=1300, cruise_tas_kt=150, cruise_ias_kt=150, ceiling_ft=20000, cruise_ft=10000, range_nm=1280, descent_rod_fpm=700, approach_ias_kt=115, vat_kt=82, touchdown_kt=78, goaround_kt=90, max_bank_deg=30, takeoff_flap_detent=1, landing_flap_detent=3),
    'PA18': TypePerf(v2_kt=45, takeoff_m=110, climb_ias_kt=60, climb_roc_fpm=960, cruise_tas_kt=96, cruise_ias_kt=96, ceiling_ft=19000, cruise_ft=6000, range_nm=350, descent_rod_fpm=500, approach_ias_kt=80, vat_kt=50, touchdown_kt=40, goaround_kt=55, max_bank_deg=30, pos_g=3.8, neg_g=-1.5, landing_flap_detent=4),
    'L5': TypePerf(v2_kt=53, takeoff_m=180, climb_ias_kt=70, climb_roc_fpm=800, cruise_tas_kt=98, cruise_ias_kt=98, ceiling_ft=14000, cruise_ft=5000, range_nm=280, descent_rod_fpm=700, approach_ias_kt=90, vat_kt=62, touchdown_kt=48, goaround_kt=68, max_bank_deg=30, pos_g=3.8, neg_g=-1.5, takeoff_flap_detent=1, landing_flap_detent=3),
    'RV10': TypePerf(v2_kt=70, takeoff_m=310, climb_ias_kt=103, climb_roc_fpm=1450, cruise_tas_kt=165, cruise_ias_kt=165, ceiling_ft=20000, cruise_ft=8000, range_nm=800, descent_rod_fpm=800, approach_ias_kt=110, vat_kt=75, touchdown_kt=65, goaround_kt=85, max_bank_deg=30, pos_g=3.8, neg_g=-1.5, landing_flap_detent=4),
    'A103': TypePerf(v2_kt=37, takeoff_m=150, climb_ias_kt=42, climb_roc_fpm=600, cruise_tas_kt=55, cruise_ias_kt=55, ceiling_ft=10000, cruise_ft=4000, range_nm=100, descent_rod_fpm=500, approach_ias_kt=60, vat_kt=40, touchdown_kt=30, goaround_kt=42, max_bank_deg=25, pos_g=3.8, neg_g=-1.5, takeoff_flap_detent=1, landing_flap_detent=2),
    'ASK21': TypePerf(v2_kt=43, takeoff_m=250, climb_ias_kt=50, climb_roc_fpm=400, cruise_tas_kt=55, cruise_ias_kt=55, ceiling_ft=18000, cruise_ft=6000, range_nm=0, descent_rod_fpm=250, approach_ias_kt=70, vat_kt=50, touchdown_kt=42, goaround_kt=50, max_bank_deg=30, pos_g=5.3, neg_g=-2.65),
    'EVOT': TypePerf(v2_kt=82, takeoff_m=500, climb_ias_kt=105, climb_roc_fpm=3000, cruise_tas_kt=200, cruise_ias_kt=200, ceiling_ft=28000, cruise_ft=16000, range_nm=1000, descent_rod_fpm=1200, approach_ias_kt=130, vat_kt=90, touchdown_kt=75, goaround_kt=105, max_bank_deg=30, pos_g=4.4, neg_g=-1.7, landing_flap_detent=4),
    'ALIA': TypePerf(v2_kt=80, takeoff_m=400, climb_ias_kt=100, climb_roc_fpm=1000, cruise_tas_kt=120, cruise_ias_kt=120, ceiling_ft=12000, cruise_ft=8000, range_nm=250, descent_rod_fpm=800, approach_ias_kt=100, vat_kt=75, touchdown_kt=65, goaround_kt=90, max_bank_deg=25, pos_g=2.5, neg_g=-0.5),
    'V22': TypePerf(v2_kt=65, takeoff_m=150, climb_ias_kt=150, climb_roc_fpm=2000, cruise_tas_kt=240, cruise_ias_kt=240, ceiling_ft=25000, cruise_ft=10000, range_nm=860, descent_rod_fpm=1500, approach_ias_kt=100, vat_kt=80, touchdown_kt=55, goaround_kt=110, max_bank_deg=30, pos_g=2.5, neg_g=-0.5),
    'F4': TypePerf(v2_kt=165, takeoff_m=1500, climb_ias_kt=320, climb_roc_fpm=6000, climb150_ias_kt=350, cruise_tas_kt=500, cruise_ias_kt=450, ceiling_ft=60000, cruise_ft=40000, range_nm=1500, descent_rod_fpm=3500, approach_ias_kt=200, vat_kt=150, touchdown_kt=140, goaround_kt=170, max_bank_deg=35, pos_g=6.5, neg_g=-3.0, takeoff_flap_detent=1, landing_flap_detent=2),
    'F14': TypePerf(v2_kt=155, takeoff_m=1200, climb_ias_kt=300, climb_roc_fpm=5000, climb150_ias_kt=330, cruise_tas_kt=550, cruise_ias_kt=300, ceiling_ft=50000, cruise_ft=40000, range_nm=1600, descent_rod_fpm=3000, approach_ias_kt=180, vat_kt=130, touchdown_kt=120, goaround_kt=150, max_bank_deg=30, pos_g=6.5, neg_g=-3.0, takeoff_flap_detent=1, landing_flap_detent=4),
    'R22': TypePerf(climb_ias_kt=55, climb_roc_fpm=1000, cruise_tas_kt=96, cruise_ias_kt=96, ceiling_ft=14000, cruise_ft=2500, range_nm=200, descent_rod_fpm=700, approach_ias_kt=55, vat_kt=55, goaround_kt=55, max_bank_deg=25, pos_g=2.5, neg_g=-0.5),
    'CBRI': TypePerf(climb_ias_kt=55, climb_roc_fpm=1000, cruise_tas_kt=90, cruise_ias_kt=90, ceiling_ft=13000, cruise_ft=2500, range_nm=380, descent_rod_fpm=700, approach_ias_kt=60, vat_kt=60, goaround_kt=55, max_bank_deg=25, pos_g=2.5, neg_g=-0.5),
    'B47J': TypePerf(climb_ias_kt=55, climb_roc_fpm=860, cruise_tas_kt=80, ceiling_ft=11000, cruise_ft=2500, range_nm=210, descent_rod_fpm=800, approach_ias_kt=55, vat_kt=15),
    'AS55': TypePerf(climb_ias_kt=70, climb_roc_fpm=1300, cruise_tas_kt=120, ceiling_ft=13500, cruise_ft=4000, range_nm=380, descent_rod_fpm=1200, approach_ias_kt=65, vat_kt=15),
    'EC25': TypePerf(climb_ias_kt=110, climb_roc_fpm=1600, climb150_ias_kt=110, cruise_tas_kt=150, ceiling_ft=20000, cruise_ft=5000, range_nm=460, descent_rod_fpm=1500, approach_ias_kt=85, vat_kt=15),
    'S64': TypePerf(climb_ias_kt=80, climb_roc_fpm=1300, cruise_tas_kt=105, ceiling_ft=9000, cruise_ft=4000, range_nm=200, descent_rod_fpm=1000, approach_ias_kt=70, vat_kt=15),
    'H47': TypePerf(climb_ias_kt=100, climb_roc_fpm=1500, climb150_ias_kt=100, cruise_tas_kt=155, ceiling_ft=20000, cruise_ft=6000, range_nm=400, descent_rod_fpm=1400, approach_ias_kt=80, vat_kt=15),
    'SCOU': TypePerf(climb_ias_kt=60, climb_roc_fpm=1400, cruise_tas_kt=105, ceiling_ft=13000, cruise_ft=3500, range_nm=275, descent_rod_fpm=1000, approach_ias_kt=55, vat_kt=15),
    'WASP': TypePerf(climb_ias_kt=60, climb_roc_fpm=1400, cruise_tas_kt=105, ceiling_ft=13000, cruise_ft=3500, range_nm=260, descent_rod_fpm=1000, approach_ias_kt=60, vat_kt=15),
    'R44': TypePerf(climb_ias_kt=60, climb_roc_fpm=1000, cruise_tas_kt=110, ceiling_ft=14000, cruise_ft=3000, range_nm=300, descent_rod_fpm=1000, approach_ias_kt=80, vat_kt=15),
    'R66': TypePerf(climb_ias_kt=60, climb_roc_fpm=1400, cruise_tas_kt=130, ceiling_ft=14600, cruise_ft=3000, range_nm=324, descent_rod_fpm=1000, approach_ias_kt=60, vat_kt=40),
    'H125': TypePerf(climb_ias_kt=65, climb_roc_fpm=1400, cruise_tas_kt=130, cruise_ias_kt=130, ceiling_ft=14600, cruise_ft=4000, range_nm=324, descent_rod_fpm=1000, approach_ias_kt=60, vat_kt=65, goaround_kt=65, max_bank_deg=25, pos_g=2.5, neg_g=-0.5),
    'AS50': TypePerf(climb_ias_kt=65, climb_roc_fpm=1400, cruise_tas_kt=130, cruise_ias_kt=130, ceiling_ft=14600, cruise_ft=4000, range_nm=324, descent_rod_fpm=1000, approach_ias_kt=65, vat_kt=65, goaround_kt=65, max_bank_deg=25, pos_g=2.5, neg_g=-0.5),
    'EC30': TypePerf(climb_ias_kt=60, climb_roc_fpm=1400, cruise_tas_kt=130, ceiling_ft=14600, cruise_ft=4000, range_nm=329, descent_rod_fpm=1000, approach_ias_kt=60, vat_kt=40),
    'B06': TypePerf(climb_ias_kt=60, climb_roc_fpm=1350, cruise_tas_kt=120, ceiling_ft=13500, cruise_ft=3500, range_nm=374, descent_rod_fpm=1100, approach_ias_kt=80, vat_kt=40),
    'B407': TypePerf(climb_ias_kt=60, climb_roc_fpm=1400, cruise_tas_kt=130, cruise_ias_kt=130, ceiling_ft=14600, cruise_ft=3500, range_nm=324, descent_rod_fpm=1000, approach_ias_kt=60, vat_kt=70, goaround_kt=60, max_bank_deg=25, pos_g=2.5, neg_g=-0.5),
    'EC35': TypePerf(climb_ias_kt=75, climb_roc_fpm=1500, climb150_ias_kt=110, cruise_tas_kt=135, cruise_ias_kt=135, ceiling_ft=20000, cruise_ft=4500, range_nm=340, descent_rod_fpm=1000, approach_ias_kt=90, vat_kt=65, goaround_kt=70, max_bank_deg=25, pos_g=2.5, neg_g=-0.5),
    'EC45': TypePerf(climb_ias_kt=110, climb_roc_fpm=1500, climb150_ias_kt=110, cruise_tas_kt=135, cruise_ias_kt=135, ceiling_ft=20000, cruise_ft=4500, range_nm=340, descent_rod_fpm=1500, approach_ias_kt=90, vat_kt=65),
    'S76': TypePerf(climb_ias_kt=75, climb_roc_fpm=1600, cruise_tas_kt=150, cruise_ias_kt=145, ceiling_ft=13800, cruise_ft=4500, range_nm=410, descent_rod_fpm=1000, approach_ias_kt=60, vat_kt=80, goaround_kt=75, max_bank_deg=25, pos_g=2.5, neg_g=-0.5),
    'A109': TypePerf(climb_ias_kt=90, climb_roc_fpm=1900, climb150_ias_kt=100, cruise_tas_kt=140, ceiling_ft=19600, cruise_ft=5000, range_nm=521, descent_rod_fpm=1000, approach_ias_kt=100, vat_kt=40),
    'A139': TypePerf(climb_ias_kt=80, climb_roc_fpm=1300, climb150_ias_kt=100, cruise_tas_kt=125, ceiling_ft=20000, cruise_ft=4500, range_nm=402, descent_rod_fpm=1000, approach_ias_kt=60, vat_kt=40),
    'B412': TypePerf(climb_ias_kt=80, climb_roc_fpm=1300, climb150_ias_kt=100, cruise_tas_kt=125, ceiling_ft=20000, cruise_ft=4500, range_nm=402, descent_rod_fpm=1000, approach_ias_kt=60, vat_kt=40),
    'UH1': TypePerf(climb_ias_kt=60, climb_roc_fpm=1755, climb150_ias_kt=80, cruise_tas_kt=110, ceiling_ft=19000, cruise_ft=4000, range_nm=275, descent_rod_fpm=1200, approach_ias_kt=60, vat_kt=40),
    'H145': TypePerf(climb_ias_kt=110, climb_roc_fpm=1500, climb150_ias_kt=110, cruise_tas_kt=135, cruise_ias_kt=135, ceiling_ft=20000, cruise_ft=5000, range_nm=340, descent_rod_fpm=1500, approach_ias_kt=90, vat_kt=65),
    'H160': TypePerf(climb_ias_kt=110, climb_roc_fpm=1500, climb150_ias_kt=110, cruise_tas_kt=135, cruise_ias_kt=135, ceiling_ft=20000, cruise_ft=5000, range_nm=340, descent_rod_fpm=1500, approach_ias_kt=90, vat_kt=65),
    'AS32': TypePerf(climb_ias_kt=110, climb_roc_fpm=1500, climb150_ias_kt=110, cruise_tas_kt=135, ceiling_ft=17000, cruise_ft=5000, range_nm=450, descent_rod_fpm=1500, approach_ias_kt=75, vat_kt=15),
    'B47G': TypePerf(climb_ias_kt=55, climb_roc_fpm=860, cruise_tas_kt=75, ceiling_ft=10500, cruise_ft=2500, range_nm=200, descent_rod_fpm=800, approach_ias_kt=55, vat_kt=15),
    'H225': TypePerf(climb_ias_kt=110, climb_roc_fpm=1600, climb150_ias_kt=110, cruise_tas_kt=150, ceiling_ft=19000, cruise_ft=5000, range_nm=460, descent_rod_fpm=1500, approach_ias_kt=80, vat_kt=15),
    'CH53': TypePerf(climb_ias_kt=100, climb_roc_fpm=1800, climb150_ias_kt=110, cruise_tas_kt=150, ceiling_ft=18500, cruise_ft=6000, range_nm=540, descent_rod_fpm=1400, approach_ias_kt=85, vat_kt=15),
    'H53': TypePerf(climb_ias_kt=100, climb_roc_fpm=1800, climb150_ias_kt=110, cruise_tas_kt=150, ceiling_ft=18500, cruise_ft=6000, range_nm=540, descent_rod_fpm=1400, approach_ias_kt=85, vat_kt=15),
    'H53S': TypePerf(climb_ias_kt=100, climb_roc_fpm=1800, climb150_ias_kt=110, cruise_tas_kt=150, ceiling_ft=18500, cruise_ft=6000, range_nm=540, descent_rod_fpm=1400, approach_ias_kt=85, vat_kt=15),
    'EH10': TypePerf(climb_ias_kt=100, climb_roc_fpm=1600, climb150_ias_kt=110, cruise_tas_kt=150, ceiling_ft=15000, cruise_ft=6000, range_nm=750, descent_rod_fpm=1400, approach_ias_kt=80, vat_kt=15),
    'AW10': TypePerf(climb_ias_kt=100, climb_roc_fpm=1600, climb150_ias_kt=110, cruise_tas_kt=150, ceiling_ft=15000, cruise_ft=6000, range_nm=750, descent_rod_fpm=1400, approach_ias_kt=80, vat_kt=15),
    'S61': TypePerf(climb_ias_kt=80, climb_roc_fpm=1300, cruise_tas_kt=120, ceiling_ft=12500, cruise_ft=4000, range_nm=450, descent_rod_fpm=1000, approach_ias_kt=75, vat_kt=15),
    'S97': TypePerf(climb_ias_kt=100, climb_roc_fpm=1800, climb150_ias_kt=120, cruise_tas_kt=180, ceiling_ft=15000, cruise_ft=6000, range_nm=320, descent_rod_fpm=1200, approach_ias_kt=80, vat_kt=15),
    'ROTO': TypePerf(climb_ias_kt=90, climb_roc_fpm=1400, climb150_ias_kt=110, cruise_tas_kt=160, ceiling_ft=13000, cruise_ft=6000, range_nm=390, descent_rod_fpm=1200, approach_ias_kt=75, vat_kt=15),
}

def takeoff_accel_kt_s(perf: TypePerf) -> float:
    """Average acceleration to five knots below V2 over 70% of the published takeoff distance."""
    if perf.v2_kt <= 5.0 or perf.takeoff_m <= 0.0:
        return 0.0
    v_ms = (perf.v2_kt - 5.0) * KNOTS_TO_MS
    return (v_ms * v_ms / (2.0 * 0.7 * perf.takeoff_m)) / KNOTS_TO_MS
