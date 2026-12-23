from pathlib import Path
p=Path("dvat/physics.py")
s=p.read_text()
start=s.index("    def advance(self, u, dt=DT):")
end=s.index("    def relative",start)
replacement='''    def advance(self, u, dt=DT):
        """Published UnrealTrackingEnv ODE method, with Gazebo quaternion interface."""
        from scipy.integrate import odeint
        from scipy.spatial.transform import Rotation
        f = float(u[0])
        wx, wy, wz = u[1:]
        k = np.array([[0., -wz, wy], [wz, 0., -wx], [-wy, wx, 0.]])
        initial = np.r_[self.position, self.velocity, rotation(self.attitude).reshape(-1)]
        gravity = np.array([0., 0., G])
        def dyn(x, t):
            r = x[6:15].reshape(3, 3)
            return np.r_[x[3:6], r[:, 2] * f / MASS - gravity, (r @ k).reshape(-1)]
        result = odeint(dyn, initial, [0., dt])[-1]
        self.position = result[:3]
        self.velocity = result[3:6]
        r = result[6:15].reshape(3,3)
        x, y, z, w = Rotation.from_matrix(r).as_quat()
        self.attitude = np.array([w, x, y, z])
        self.acceleration = r[:, 2] * f / MASS - gravity

'''
assert "Exact zero-order hold" in s[start:end]
p.write_text(s[:start]+replacement+s[end:])
