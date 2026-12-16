# Versions of the frozen generator v1.5 (only settings change; generator.py and settings.yaml stay as frozen)
V0  = v1.5 as frozen (data/synthetic/v1_5)
V1_weak (folder data/synthetic/V1_weak; "V1" clashes with "v1" on Windows)  weak cycle effect: population.responder_share_adhd=0.44, population.responder_effect_sd=[0.8,1.2]   (preprint lower CI)
V2  strong cycle effect: population.responder_share_adhd=0.64, population.responder_effect_sd=[1.5,2.0] (preprint upper CI)
V5  messy engagement: checkin_layer.checkin_rate=[5.9,4.1] (mean 0.59), checkin_layer.decline_per_week=0.02, checkin_layer.copy_yesterday=[3.3,6.7] (mean 0.33)
V9a/b/c  V0 with seeds 20261204 / 20261205 / 20261206
