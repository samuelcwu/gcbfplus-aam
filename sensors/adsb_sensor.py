"""adsb_sensor.py - gpsSensor-style ADS-B message generator driven by truth.

    sensor = ADSBSensor(icao=0xA1B2C3, callsign="TEST123")
    msgs = sensor(t, lla, vel_ned)      # call every sim step, returns list of messages

Inputs per call
    t        sim time [s]
    lla      (lat deg, lon deg, alt m MSL)
    vel_ned  (north, east, down) [m/s]

Output: list of ADSBMessage(time, type, hex) emitted at their scheduled rates
(position 2 Hz alternating even/odd CPR, velocity 2 Hz, identification 0.2 Hz
by default), so the sim step can be faster or slower than the message rates.
Position/velocity noise is added *before* encoding, like gpsSensor; CPR/altitude
quantization happens naturally in the encoder.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

M2FT = 3.280839895
MS2KT = 1.943844492
MS2FPM = 196.850394
R_EARTH = 6378137.0

_CHARSET = "#ABCDEFGHIJKLMNOPQRSTUVWXYZ#####_###############0123456789######"
_GEN = 0xFFF409  # Mode S CRC-24 generator (without the leading x^24 term)


# ----------------------------------------------------------------- CRC ----
def crc24(bits_int: int, nbits: int) -> int:
    """Remainder of (data * x^24) mod generator, data given as nbits-wide int."""
    reg = bits_int << 24
    gen = (1 << 24) | _GEN
    for i in range(nbits + 23, 23, -1):
        if reg & (1 << i):
            reg ^= gen << (i - 24)
    return reg & 0xFFFFFF


# ----------------------------------------------------------------- CPR ----
def _nl(lat: float) -> int:
    lat = abs(lat)
    if lat == 0:
        return 59
    if lat == 87:
        return 2
    if lat > 87:
        return 1
    nz = 15
    a = 1 - math.cos(math.pi / (2 * nz))
    b = math.cos(math.pi * lat / 180) ** 2
    return int(math.floor(2 * math.pi / math.acos(1 - a / b)))


def cpr_encode(lat: float, lon: float, odd: int) -> tuple[int, int]:
    dlat = 360.0 / (60 - odd)
    yz = math.floor(2**17 * ((lat % dlat) / dlat) + 0.5)
    rlat = dlat * (yz / 2**17 + math.floor(lat / dlat))
    dlon = 360.0 / max(_nl(rlat) - odd, 1)
    xz = math.floor(2**17 * ((lon % dlon) / dlon) + 0.5)
    return yz & 0x1FFFF, xz & 0x1FFFF


# ------------------------------------------------------------- encoders ----
def _frame(icao: int, me: int, ca: int = 5) -> str:
    head = (17 << 3 | ca) << 24 | icao                      # 32 bits
    body = head << 56 | me                                  # 88 bits
    return f"{body << 24 | crc24(body, 88):028X}"


def encode_position(icao, lat, lon, alt_m, odd, tc=11, ss=0) -> str:
    n = int(round((alt_m * M2FT + 1000) / 25))
    n = min(max(n, 0), 0x7FF)
    alt12 = ((n >> 4) << 5) | (1 << 4) | (n & 0xF)         # Q-bit = 1
    yz, xz = cpr_encode(lat, lon, odd)
    me = (tc << 51 | ss << 49 | alt12 << 36 | 0 << 35 | odd << 34 | yz << 17 | xz)
    return _frame(icao, me)


def encode_velocity(icao, vn, ve, vd, nuc=0) -> str:
    """TC19 subtype 1 (ground speed). Inputs m/s, vd positive down."""
    ve_kt, vn_kt = ve * MS2KT, vn * MS2KT
    s_ew, s_ns = int(ve_kt < 0), int(vn_kt < 0)
    v_ew = min(int(round(abs(ve_kt))) + 1, 1023)
    v_ns = min(int(round(abs(vn_kt))) + 1, 1023)
    vr_fpm = -vd * MS2FPM                                   # up positive
    s_vr = int(vr_fpm < 0)
    vr = min(int(round(abs(vr_fpm) / 64)) + 1, 511)
    me = (19 << 51 | 1 << 48 | 0 << 47 | 0 << 46 | nuc << 43 | s_ew << 42
          | v_ew << 32 | s_ns << 31 | v_ns << 21 | 0 << 20 | s_vr << 19
          | vr << 10 | 0 << 8 | 0 << 7 | 0)
    return _frame(icao, me)


def encode_ident(icao, callsign: str, category=0, tc=4) -> str:
    cs = callsign.upper().ljust(8)[:8]
    bits = 0
    for ch in cs:
        bits = bits << 6 | (_CHARSET.index(ch) if ch in _CHARSET else 32)
    # characters not in the charset (incl. space) map to index 32 (space)
    me = tc << 51 | category << 48 | bits
    return _frame(icao, me)


# -------------------------------------------------------------- struct ----
@dataclass
class ADSBStruct:
    """Mirrors the message struct returned by MATLAB's adsbTransponder."""
    ICAO: str                 # six hex characters
    Time: float               # s
    Category: int             # adsbCategory code (0 = no information)
    Callsign: str             # eight characters, space padded
    Latitude: float           # deg
    Longitude: float          # deg
    Altitude: float           # m
    Veast: float              # m/s
    Vnorth: float             # m/s
    ClimbRate: float          # m/s, positive up
    Heading: float            # deg, 0-360, clockwise from north
    NACPosition: int          # 0-11
    GeometricVerticalAccuracy: int   # 0-2
    NACVelocity: int          # 0-4

    def asdict(self):
        return asdict(self)


def _nac_p(epu95_m):          # horizontal position, 95 % radius in metres
    for nac, lim in ((11, 3), (10, 10), (9, 30), (8, 93), (7, 185),
                     (6, 556), (5, 926), (4, 1852)):
        if epu95_m < lim:
            return nac
    return 0


def _gva(vepu95_m):           # vertical position, 95 % in metres
    return 2 if vepu95_m <= 45 else 1 if vepu95_m <= 150 else 0


def _nac_v(verr95_ms):        # horizontal velocity, 95 % in m/s
    for nac, lim in ((4, 0.3), (3, 1), (2, 3), (1, 10)):
        if verr95_ms < lim:
            return nac
    return 0


# -------------------------------------------------------------- sensor ----
@dataclass
class ADSBMessage:
    time: float
    kind: str       # "pos" | "vel" | "ident"
    hex: str
    struct: ADSBStruct | None = None   # the values that were encoded


class ADSBSensor:
    def __init__(self, icao: int, callsign: str = "SIM0001",
                 pos_rate=2.0, vel_rate=2.0, ident_rate=0.2,
                 horiz_pos_std=3.0, vert_pos_std=5.0, vel_std=0.1,
                 pos_tau=1000.0, pos_bias=(0.0, 0.0, 0.0), seed=None):
        self.icao, self.callsign = icao, callsign
        self.period = {"pos": 1 / pos_rate, "vel": 1 / vel_rate,
                       "ident": 1 / ident_rate}
        self.next = {k: None for k in self.period}
        self.sig_h, self.sig_v, self.sig_vel = horiz_pos_std, vert_pos_std, vel_std
        self.pos_tau = pos_tau              # Gauss-Markov time constant [s]
        self.pos_bias = np.asarray(pos_bias, float)   # constant N/E/U-down offset [m]
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self._odd = 0
        self._err = None        # Gauss-Markov position error state (N, E, Up) [m]
        self._vnoise = None     # white velocity noise, held for repeated calls at same t
        self._tprev = None

    def sample(self, t, lla, vel_ned) -> ADSBStruct:
        """One noisy ADS-B report as a struct (like adsbTransponder's output).

        Call this every step if you just want the struct; no rate scheduling.
        """
        lat, lon, alt = lla
        vn, ve, vd = vel_ned
        # --- position error: first-order Gauss-Markov per axis (N, E, Up) ---
        # e[k+1] = phi*e[k] + w,  phi = exp(-dt/tau),  var(w) = sigma^2 (1 - phi^2)
        # => stationary std = sigma, autocorrelation exp(-lag/tau). Exact for any dt;
        # repeated calls at the same t (dt = 0) return the same error.
        sig = np.array([self.sig_h, self.sig_h, self.sig_v])
        if self._tprev is not None and t < self._tprev:
            raise ValueError("time must be non-decreasing; call reset() to restart")
        advanced = self._tprev is None or t > self._tprev
        if self._err is None:
            self._err = self.rng.normal(0, sig)          # start in steady state
        elif advanced:
            phi = math.exp(-(t - self._tprev) / self.pos_tau)
            self._err = phi * self._err + self.rng.normal(0, sig * math.sqrt(1 - phi**2))
        # --- velocity error: white, redrawn once per new time stamp ---
        if advanced:
            self._vnoise = self.rng.normal(0, self.sig_vel, 3)
        self._tprev = t
        dn, de, dh = (float(x) for x in self._err + self.pos_bias)
        vn, ve, vd = (float(x) for x in (vn, ve, vd) + self._vnoise)
        return ADSBStruct(
            ICAO=f"{self.icao:06X}", Time=float(t), Category=0,
            Callsign=self.callsign.upper().ljust(8)[:8],
            Latitude=lat + math.degrees(dn / R_EARTH),
            Longitude=lon + math.degrees(de / (R_EARTH * math.cos(math.radians(lat)))),
            Altitude=alt + dh, Veast=ve, Vnorth=vn, ClimbRate=-vd,
            Heading=math.degrees(math.atan2(ve, vn)) % 360,
            NACPosition=_nac_p(2.448 * self.sig_h),
            GeometricVerticalAccuracy=_gva(1.96 * self.sig_v),
            NACVelocity=_nac_v(2.448 * self.sig_vel))

    def __call__(self, t, lla, vel_ned) -> list[ADSBMessage]:
        out = []
        for kind in ("pos", "vel", "ident"):
            if self.next[kind] is None:
                self.next[kind] = t
            if t + 1e-9 < self.next[kind]:
                continue
            self.next[kind] += self.period[kind]
            st = self.sample(t, lla, vel_ned)
            if kind == "pos":
                h = encode_position(self.icao, st.Latitude, st.Longitude,
                                    st.Altitude, self._odd)
                self._odd ^= 1
            elif kind == "vel":
                h = encode_velocity(self.icao, st.Vnorth, st.Veast, -st.ClimbRate)
            else:
                h = encode_ident(self.icao, self.callsign)
            out.append(ADSBMessage(t, kind, h, st))
        return out