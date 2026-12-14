from periapsis.params import params as par
from periapsis.params import covered_parameters, build_transform_functions
from periapsis.utils.solvers import solve_kepler,_orbit_coords_nu
from periapsis.params.transforms import q_f_to_photocenter_factor
import numpy as np
from types import MappingProxyType

_astrometry_param_names = {
    "": {par.P, par.e, par.Tp, par.Tepoch, par.A, par.B, par.F, par.G}, # Relative astrometry
    "1": {par.P, par.e, par.Tp, par.Tepoch, par.A1, par.B1, par.F1, par.G1}, # Primary astrometry
    "2": {par.P, par.e, par.Tp, par.Tepoch, par.A2, par.B2, par.F2, par.G2}, # Secondary astrometry
}

_astrometry_ang_param_names = {
    "": {par.P, par.e, par.Tp, par.Tepoch, par.ang(par.A), par.ang(par.B), par.ang(par.F), par.ang(par.G)}, # Relative astrometry
    "1": {par.P, par.e, par.Tp, par.Tepoch, par.ang(par.A1), par.ang(par.B1), par.ang(par.F1), par.ang(par.G1)}, # Primary astrometry
    "2": {par.P, par.e, par.Tp, par.Tepoch, par.ang(par.A2), par.ang(par.B2), par.ang(par.F2), par.ang(par.G2)}, # Secondary astrometry
}

_astrometry_linear_param_names = {
    "":  {par.dalpha, par.ddelta, par.parallax, par.mu_alpha, par.mu_delta, par.dmu_alpha,par.dmu_delta},
    "1": {par.dalpha, par.ddelta, par.parallax, par.mu_alpha, par.mu_delta, par.dmu_alpha,par.dmu_delta},
    "2": {par.dalpha, par.ddelta, par.parallax, par.mu_alpha, par.mu_delta, par.dmu_alpha,par.dmu_delta},
}
_rv_param_names = {
    "": {par.K, par.e, par.Tp, par.Tepoch, par.P, par.omega}, # Relative RVs
    "1": {par.K1, par.e, par.Tp, par.Tepoch, par.P, par.omega1}, # Primary RVs
    "2": {par.K2, par.e, par.Tp, par.Tepoch, par.P, par.omega2} # Secondary RVs
}

_rv_linear_param_names = {
    "": {par.gamma, par.dgamma},
    "1": {par.gamma, par.dgamma},
    "2": {par.gamma, par.dgamma}
}

_xyz_param_names = {
    "": {par.P, par.e, par.a, par.Tp, par.Tepoch, par.omega, par.Omega, par.i, par.dalpha, par.ddelta, par.distance, par.mu_alpha, par.mu_delta, par.gamma}, # Relative 3D position
    "1": {par.P, par.e, par.a1, par.Tp, par.Tepoch, par.omega1, par.Omega1, par.i, par.dalpha, par.ddelta, par.distance, par.mu_alpha, par.mu_delta, par.gamma}, # Primary 3D position
    "2": {par.P, par.e, par.a2, par.Tp, par.Tepoch, par.omega2, par.Omega2, par.i, par.dalpha, par.ddelta, par.distance, par.mu_alpha, par.mu_delta, par.gamma}, # Secondary 3D position
}
_vxyz_param_names = {
    "": {par.P, par.e, par.a, par.Tp, par.Tepoch, par.omega, par.Omega, par.i, par.dalpha, par.ddelta, par.distance, par.mu_alpha, par.mu_delta, par.gamma}, # Relative 3D velocity
    "1": {par.P, par.e, par.a1, par.Tp, par.Tepoch, par.omega1, par.Omega1, par.i, par.dalpha, par.ddelta, par.distance, par.mu_alpha, par.mu_delta, par.gamma}, # Primary 3D velocity
    "2": {par.P, par.e, par.a2, par.Tp, par.Tepoch, par.omega2, par.Omega2, par.i, par.dalpha, par.ddelta, par.distance, par.mu_alpha, par.mu_delta, par.gamma} # Secondary 3D velocity
}

_gaia_param_names = {
    "": {par.P, par.e, par.Tp,  par.ang(par.A), par.ang(par.B), par.ang(par.F), par.ang(par.G), par.parallax, par.ang(par.dalpha), par.ang(par.ddelta), par.ang(par.mu_alpha), par.ang(par.mu_delta)}, # Relative Gaia astrometry
    "1": {par.P, par.e, par.Tp, par.ang(par.A1), par.ang(par.B1), par.ang(par.F1), par.ang(par.G1), par.parallax, par.ang(par.dalpha), par.ang(par.ddelta), par.ang(par.mu_alpha), par.ang(par.mu_delta)}, # Primary Gaia astrometry
    "2": {par.P, par.e, par.Tp, par.ang(par.A2), par.ang(par.B2), par.ang(par.F2), par.ang(par.G2), par.parallax, par.ang(par.dalpha), par.ang(par.ddelta), par.ang(par.mu_alpha), par.ang(par.mu_delta)} # Secondary Gaia astrometry
}

class Orbit():
    """Class representing an orbit defined by a set of orbital elements."""
    def __init__(self, *, velocity_ratio=None, **kwparams):
        """
        A Keplerian orbit is defined by orbital parameters. 7 independent parameters are required to fully specify a 3D orbit, but less may be needed in some contexts.

        velocity_ratio optionally gives the conversion factor to convert from units of (time/distance) to the preferred units for velocity. If none is specified, a warning will be raised whenever a method that computes velocity is called.
        """
        self._params = dict(kwparams)
        if 'Tepoch' not in self._params:
            self._params['Tepoch'] = 0.0
        self._covered_params = covered_parameters(set(self.params.keys()))
        self.astrometry_param_sets = {"": None, "1": None, "2": None}
        self.rv_param_sets = {"": None, "1": None, "2": None}
        self.xyz_param_sets = {"": None, "1": None, "2": None}
        self.vxyz_param_sets = {"": None, "1": None, "2": None}
        self._derived_params = dict(self.params)
        self._velocity_ratio = velocity_ratio
        self._check_params()

    @property
    def params(self):
        return MappingProxyType(self._params)

    @property
    def covered_params(self):
        return frozenset(self._covered_params)

    @property
    def derived_params(self):
        return MappingProxyType(self._derived_params)

    @property
    def velocity_ratio(self):
        return self._velocity_ratio

    def __getitem__(self, key):
        if key in self.params:
            return self.params[key]
        elif key in self.derived_params:
            return self.derived_params[key]
        elif key in self.covered_params:
            transform = build_transform_functions(self.params, [key])
            self._derived_params[key] = transform(**self.params)[key]
            return self._derived_params[key]
        else:
            raise KeyError(f"Parameter '{key}' is not defined by the provided parameters.")


    def __setitem__(self, key, value):
        raise TypeError("Orbit parameters are read-only. To modify parameters, create a new Orbit instance with the desired parameters.")

    def __contains__(self, key):
        return key in self.params or key in self.derived_params or key in self.covered_params

    def _check_params(self):
        if len(self.params) <= 1:
            raise ValueError("Insufficient orbital parameters provided.")

        # TODO more efficient check for whether any of the required parameter sets are covered by the provided parameters.
        #     missing_astrometry_params = {"relative" if sys == "" else sys: _astrometry_param_names[sys] - self.covered_params for sys in ("", "1", "2")}
        #     missing_rv_params = {"relative" if sys == "" else sys: _rv_param_names[sys] - self.covered_params for sys in ("", "1", "2")}
        #     missing_xyz_params = {"relative" if sys == "" else sys: _xyz_param_names[sys] - self.covered_params for sys in ("", "1", "2")}
        #     missing_vxyz_params = {"relative" if sys == "" else sys: _vxyz_param_names[sys] - self.covered_params for sys in ("", "1", "2")}
        #     raise ValueError("Insufficient orbital parameters provided to define any orbit. Missing parameters:\n"
        #                      f"  - Astrometry: {missing_astrometry_params}\n"
        #                      f"  - RV: {missing_rv_params}\n"
        #                      f"  - XYZ: {missing_xyz_params}\n"
        #                      f"  - VXYZ: {missing_vxyz_params}")
        # TODO add more validation to check for valid parameter values (e.g. e should be between 0 and 1)

    def _ensure_derived_params(self, required_params):
        missing_params = required_params - frozenset(self.derived_params.keys())
        if missing_params:
            transform = build_transform_functions(self.params, sorted(missing_params))
            self._derived_params.update(transform(**self.params))

    def astrometry(self, t, plxf_x, plxf_y, system=None,flux_ratio=None):
        """
        Computes the astrometric position of the orbit at time(s) t. 
        
        Returns the position as a tuple (x, y) in the plane of the sky where x and y are floats or an array of floats matching the shape of t.
        """
        if system is None or str(system) not in {'1', '2', 'relative'}:
            raise ValueError(f"`system` must be provided for astrometry. It can be either '1', '2', or 'relative'.")
        system = "" if system == "relative" else str(system)

        alpha, delta = self.pure_orbit(t, system=system)

        if flux_ratio is not None:
            self._ensure_derived_params({par.q})
            factor = q_f_to_photocenter_factor(self.derived_params[par.q], flux_ratio, system)
            alpha = factor * alpha
            delta = factor * delta

        t = np.asarray(t)
        dt = t - self.derived_params['Tepoch']
        alpha, delta = self._add_astrometry_linear_params(alpha, delta, dt, plxf_x, plxf_y, system)
            
        return alpha, delta

    def astrometry_ang(self, t, plxf_x, plxf_y, system=None, flux_ratio=None):
        """
        Computes the astrometric position of the orbit at time(s) t in angular units. 
        
        Returns the position as a tuple (alpha, delta) in the plane of the sky where alpha and delta are floats or an array of floats matching the shape of t.
        """
        if system is None or str(system) not in {'1', '2', 'relative'}:
            raise ValueError(f"`system` must be provided for astrometry_ang. It can be either '1', '2', or 'relative'.")
        system = "" if system == "relative" else str(system)

        alpha, delta = self.pure_orbit_ang(t, system=system)

        if flux_ratio is not None:
            self._ensure_derived_params({par.q})
            factor = q_f_to_photocenter_factor(self.derived_params[par.q], flux_ratio, system)
            alpha = factor * alpha
            delta = factor * delta

        t = np.asarray(t)
        dt = t - self.derived_params[par.Tepoch]
        alpha, delta = self._add_astrometry_linear_params_ang(alpha, delta, dt, plxf_x, plxf_y, system)
            
        return alpha, delta

    def _add_astrometry_linear_params(self,alpha,delta,dt,plxf_x,plxf_y,system):
        values = self.derived_params
        if par.dalpha in values:
            alpha += values[par.dalpha] 
        if par.ddelta in values:
            delta += values[par.ddelta]
        if par.mu_alpha in values:
            alpha += values[par.mu_alpha] * dt
        if par.mu_delta in values:
            delta += values[par.mu_delta] * dt

        if (
            par.parallax in values and
            plxf_x is not None and plxf_y is not None
        ):
            alpha += values[par.parallax] * plxf_x
            delta += values[par.parallax] * plxf_y

        if par.dmu_alpha in values:
            alpha += 0.5*values[par.dmu_alpha] * dt**2

        if par.dmu_delta in values:
            delta += 0.5*values[par.dmu_delta] * dt**2

        return alpha, delta

    def _add_astrometry_linear_params_ang(self,alpha,delta,dt,plxf_x,plxf_y,system):
        values = self.derived_params
        if par.ang(par.dalpha) in values:
            alpha += values[par.ang(par.dalpha)]
        if par.ang(par.ddelta) in values:
            delta += values[par.ang(par.ddelta)]
        if par.ang(par.mu_alpha) in values:
            alpha += values[par.ang(par.mu_alpha)] * dt
        if par.ang(par.mu_delta) in values:
            delta += values[par.ang(par.mu_delta)] * dt

        if (
            par.parallax in values and
            plxf_x is not None and plxf_y is not None
        ):
            alpha += values[par.parallax] * plxf_x
            delta += values[par.parallax] * plxf_y

        if par.ang(par.dmu_alpha) in values:
            alpha += 0.5*values[par.ang(par.dmu_alpha)] * dt**2

        if par.ang(par.dmu_delta) in values:
            delta += 0.5*values[par.ang(par.dmu_delta)] * dt**2

        return alpha, delta
    
    def pure_orbit(self,t,system=None):
        '''
        Computes the astrometric position of the orbit at time(s) t without any linear motion or parallax.
        '''
        if system is None or str(system) not in {'1', '2', 'relative',""}:
                raise ValueError(f"`system` must be provided for astrometry. It can be either '1', '2', or 'relative'.")
        system = "" if system == "relative" else str(system)
    
        self._ensure_derived_params(_astrometry_param_names[system])

        t = np.asarray(t)
        P = self.derived_params[par.P]
        e = self.derived_params[par.e]
        Tp = self.derived_params[par.Tp]

        X,Y,_ = _orbit_coords_nu(P,e,Tp,t)

        alpha = self.derived_params[par.system(par.B, system)] * X + self.derived_params[par.system(par.G, system)] * Y
        delta = self.derived_params[par.system(par.A, system)] * X + self.derived_params[par.system(par.F, system)] * Y

        return alpha, delta

    def pure_orbit_ang(self,t,system=None):
        '''
        Computes the astrometric position of the orbit at time(s) t in angular units without any linear motion or parallax.
        '''
        if system is None or str(system) not in {'1', '2', 'relative',""}:
                raise ValueError(f"`system` must be provided for astrometry. It can be either '1', '2', or 'relative'.")
        system = "" if system == "relative" else str(system)
    
        self._ensure_derived_params(_astrometry_ang_param_names[system])

        t = np.asarray(t)
        P = self.derived_params[par.P]
        e = self.derived_params[par.e]
        Tp = self.derived_params[par.Tp]

        X,Y,_ = _orbit_coords_nu(P,e,Tp,t)

        alpha = self.derived_params[par.ang(par.system(par.B, system))] * X + self.derived_params[par.ang(par.system(par.G, system))] * Y
        delta = self.derived_params[par.ang(par.system(par.A, system))] * X + self.derived_params[par.ang(par.system(par.F, system))] * Y

        return alpha, delta




    def gaia_astrometry(self, t,spsi,cpsi,par_factor, system=None, flux_ratio=None):
        """
        Computes astrometric position of orbit at time(s) t for Gaia data
        """
        if system is None or str(system) not in {'1', '2', 'relative'}:
            raise ValueError(f"`system` must be provided for astrometry. It can be either '1', '2', or 'relative'.")
        system = "" if system == "relative" else str(system)

        self._ensure_derived_params(_gaia_param_names[system])

        t = np.asarray(t)
        X,Y,_ = _orbit_coords_nu(self.derived_params[par.P],self.derived_params[par.e],self.derived_params[par.Tp],t)

        
        wss = self._wss(t, spsi, cpsi, par_factor, system)

        wk = (
            (
                self.derived_params[par.ang(par.system(par.B, system))] * X
                + self.derived_params[par.ang(par.system(par.G, system))] * Y
            ) * spsi
            + (
                self.derived_params[par.ang(par.system(par.A, system))] * X
                + self.derived_params[par.ang(par.system(par.F, system))] * Y
            ) * cpsi
        )

        if flux_ratio is not None:
            self._ensure_derived_params({par.q})
            factor = q_f_to_photocenter_factor(
                self.derived_params[par.q], flux_ratio, system
            )
            wk = factor * wk
        return wss + wk

    def _wss(self, t, spsi, cpsi, par_factor, system):
        """
        Computes the linear motion and parallax contribution to Gaia astrometry.
        """
        dt = t - self.derived_params['Tepoch']
        values = self.derived_params
        wss = 0.0
        if 'dalpha_ang' in values:
            wss += (values['dalpha_ang']) * spsi
        if 'mu_alpha_ang' in values:
            wss += (values['mu_alpha_ang']) * dt * spsi
        if 'mu_delta_ang' in values:
            wss += (values['mu_delta_ang']) * dt * cpsi
        if 'ddelta_ang' in values:
            wss += (values['ddelta_ang']) * cpsi
        if 'parallax' in values:
            wss += values['parallax'] * par_factor

        if 'dmu_alpha_ang' in values:
            wss += 0.5 * (values['dmu_alpha_ang']) * dt**2 * spsi
        if 'dmu_delta_ang' in values:
            wss += 0.5 * (values['dmu_delta_ang']) * dt**2 * cpsi


        return wss

    def rv(self, t, system=None):
        """
        Computes the radial velocity of the orbit at time(s) t. 
        
        Returns the radial velocity as a float or array of floats matching the shape of t.
        """
        if system is None or str(system) not in {'1', '2', 'relative'}:
            raise ValueError(f"`system` must be provided for radial velocity. It can be either '1', '2', or 'relative'.")
        system = "" if system == "relative" else str(system)

        self._ensure_derived_params(_rv_param_names[system])
        
        t = np.asarray(t)

        _, _, true_anomaly = _orbit_coords_nu(self.derived_params[par.P], self.derived_params[par.e], self.derived_params[par.Tp], t)
        rv = self.derived_params[par.system(par.K, system)] * (np.cos(true_anomaly + self.derived_params[par.system(par.omega, system)]) + self.derived_params[par.e] * np.cos(self.derived_params[par.system(par.omega, system)]))
        rv *= self.velocity_ratio if self.velocity_ratio is not None else 1.0
        dt = t - self.derived_params[par.Tepoch]
        rv = self._add_rv_linear_params(rv, dt,system)
        return rv

    def _add_rv_linear_params(self, rv, dt,system):
        values = self.derived_params
        if par.gamma in values and system != "":
            rv += values[par.gamma]
        if par.dgamma in values:
            rv += values[par.dgamma] * dt
        return rv
    
    def xyz(self, t, system=None):
        """
        Computes the 3D position of the orbit at time(s) t, where the x-y plane is the plane of the sky. 
        
        Returns the position as a tuple (x, y, z) where x, y, and z are floats or arrays of floats matching the shape of t.
        """

        if system is None or str(system) not in {'1', '2', 'relative'}:
            raise ValueError(f"`system` must be provided for 3D position. It can be either '1', '2', or 'relative'.")
        system = "" if system == "relative" else str(system)

        self._ensure_derived_params(_xyz_param_names[system])

        raise NotImplementedError("The xyz method is not implemented yet.")
        x=float('nan')
        y=float('nan')
        z=float('nan')
        return x, y, z
    
    def vxyz(self, t, system=None):
        """
        Computes the 3D velocity of the orbit at time(s) t, where the x-y plane is the plane of the sky. 
        
        Returns the velocity as a tuple (vx, vy, vz) where vx, vy, and vz are floats or arrays of floats matching the shape of t.
        """

        if system is None or str(system) not in {'1', '2', 'relative'}:
            raise ValueError(f"`system` must be provided for 3D velocity. It can be either '1', '2', or 'relative'.")
        system = "" if system == "relative" else str(system)

        self._ensure_derived_params(_vxyz_param_names[system])
        # raise ValueError(f"Insufficient orbital parameters provided to compute 3D velocity. Unable to calculate parameters for system {system}: {_vxyz_param_names[system] - self.covered_params}")

        raise NotImplementedError("The vxyz method is not implemented yet.")
        vx=float('nan')
        vy=float('nan')
        vz=float('nan')
        return vx, vy, vz
        
