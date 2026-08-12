"""
Konversi posisi target di frame -> perintah gerak hexapod (turn_rate, forward_speed).

Heading: PID berbasis offset horizontal bbox center dari center frame.
Jarak: proportional + deadband berbasis tinggi bbox (h), bukan area,
karena h lebih stabil terhadap crop parsial saat target di pinggir frame.

CATATAN KALIBRASI (wajib, sebelum demo):
h_target_px dan h_too_close_px HARUS ditentukan empiris di lokasi demo asli,
bukan angka tebakan. Caranya: taruh orang di jarak "ideal following" dan jarak
"terlalu dekat", ukur tinggi bbox di kedua kondisi itu, baru masukkan ke sini.
Ini berlaku sama baik kamera nanti tilt-up atau mount ditinggikan.
"""


class PID:
    def __init__(self, kp, ki, kd, out_limit):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_limit = out_limit
        self._int = 0.0
        self._prev_err = 0.0

    def reset(self):
        self._int = 0.0
        self._prev_err = 0.0

    def step(self, error, dt):
        self._int += error * dt
        deriv = (error - self._prev_err) / dt if dt > 0 else 0.0
        self._prev_err = error
        out = self.kp * error + self.ki * self._int + self.kd * deriv
        return max(-self.out_limit, min(self.out_limit, out))


class FollowController:
    def __init__(self, frame_w, frame_h,
                 h_target_px=220, h_too_close_px=280,
                 h_deadband_px=15,
                 use_width=True,
                 w_target_px=240, w_too_close_px=330,
                 w_deadband_px=20,
                 heading_pid=(0.9, 0.0, 0.15, 1.0),
                 forward_gain=0.01, forward_max=1.0,
                 backward_speed=-0.25):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.h_target = h_target_px
        self.h_too_close = h_too_close_px
        self.h_deadband = h_deadband_px
        self.use_width = use_width
        self.w_target = w_target_px
        self.w_too_close = w_too_close_px
        self.w_deadband = w_deadband_px
        self.heading_pid = PID(*heading_pid)
        self.forward_gain = forward_gain
        self.forward_max = forward_max
        self.backward_speed = backward_speed

    def compute(self, target, dt):
        """
        target: dict dari TargetTracker atau None
        returns: (turn_rate [-1..1], forward_speed [-1..1], state_str)
        """
        if target is None:
            self.heading_pid.reset()
            return 0.0, 0.0, "IDLE"

        cx = target["cx"]
        
        # Pilih metrik ukuran: Lebar (w) jika use_width=True, mengabaikan Tinggi (h)
        if self.use_width:
            val = target.get("w", target["bbox"][2] - target["bbox"][0])
            target_val = self.w_target
            too_close_val = self.w_too_close
            deadband_val = self.w_deadband
        else:
            val = target["h"]
            target_val = self.h_target
            too_close_val = self.h_too_close
            deadband_val = self.h_deadband

        err_x = (cx - self.frame_w / 2.0) / (self.frame_w / 2.0)
        turn_rate = self.heading_pid.step(err_x, dt)

        # 3 Kondisi Jarak Berdasarkan Lebar Bounding Box (w):
        # 1. TOO_CLOSE: Lebar target lebar/besar -> Terlalu Dekat -> Mundur
        if val >= too_close_val:
            forward_speed = self.backward_speed  # Kecepatan negatif = MUNDUR pada hexapod
            state = "TOO_CLOSE"
        # 2. HOLD_DISTANCE: Lebar target pas (dalam rentang deadband target_val) -> Diam / Stop
        elif abs(val - target_val) <= deadband_val:
            forward_speed = 0.0
            state = "HOLD_DISTANCE"
        # 3. APPROACH: Lebar target kecil -> Target Jauh -> Maju Mengikuti Target
        elif val < target_val:
            forward_speed = min(self.forward_max, self.forward_gain * (target_val - val))
            state = "APPROACH"
        # Kondisi transisi antara (target_val + deadband) s.d. too_close_val -> Tetap Jaga Jarak / Diam
        else:
            forward_speed = 0.0
            state = "HOLD_DISTANCE"

        return turn_rate, forward_speed, state
