import math, numpy as np
from adsb_sensor import ADSBSensor, R_EARTH
tau, sig_h, sig_v = 50.0, 3.0, 5.0
s = ADSBSensor(0xA1B2C3, horiz_pos_std=sig_h, vert_pos_std=sig_v, vel_std=0.1,
               pos_tau=tau, seed=0)
lat0, lon0, h0 = 42.36, -71.01, 3000.0
E = []
for k in range(100000):                      # 1 Hz, fixed truth
    st = s.sample(float(k), (lat0, lon0, h0), (0, 0, 0))
    E.append([math.radians(st.Latitude - lat0) * R_EARTH,
              math.radians(st.Longitude - lon0) * R_EARTH * math.cos(math.radians(lat0)),
              st.Altitude - h0])
E = np.array(E)
print("std  N/E/U:", E.std(0).round(2), " expected", [sig_h, sig_h, sig_v])
for lag in (1, 25, 50, 100):
    r = [np.corrcoef(E[:-lag, i], E[lag:, i])[0, 1] for i in range(3)]
    print(f"autocorr lag {lag:3d}s:", np.round(r, 3), " expected", round(math.exp(-lag/tau), 3))
# same-time calls are consistent; irregular dt works
a = s.sample(1e5, (lat0, lon0, h0), (0, 0, 0)); b = s.sample(1e5, (lat0, lon0, h0), (0, 0, 0))
print("same-t identical:", a.Latitude == b.Latitude and a.Veast == b.Veast)
