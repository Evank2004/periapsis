from .common import SystemData, _gaussian_log_likelihood
from periapsis.model.orbit import Orbit
from periapsis.params.params import flux_parameter
from periapsis.utils.solvers import solve_kepler
from typing import Mapping, Any, Optional
from .data import Data
import numpy as np



class GaiaData(SystemData):
    def __init__(self, spsi,cpsi,t,plx_fac,x,err,units: Optional[Mapping[str, Any]] = None, system=None, ref_epoch=None, band=None):
        super().__init__(system, units)
        required_units = {"t", "x", "err"}
        missing_units = required_units - self.unit_system.units.keys()
        if missing_units:
            raise ValueError(f"Missing units for Gaia data: {sorted(missing_units)}")
        if self.unit_system.get_parameter_dimension("t") != "time":
            raise ValueError("Unit for 't' must represent time.")
        if self.unit_system.get_parameter_dimension("x") != "angle":
            raise ValueError("Unit for Gaia 'x' must represent an angle.")

        self.spsi = np.atleast_1d(spsi)
        self.cpsi = np.atleast_1d(cpsi)
        self.t = np.atleast_1d(t)
        self.plx_fac = np.atleast_1d(plx_fac)
        self.x = np.atleast_1d(x)
        self.err = np.atleast_1d(err)
        if self.x.shape != self.t.shape:
            raise ValueError("x must have the same shape as t")
        if self.spsi.shape != self.t.shape:
            self.spsi = np.broadcast_to(self.spsi, self.t.shape)
        if self.cpsi.shape != self.t.shape:
            self.cpsi = np.broadcast_to(self.cpsi, self.t.shape)
        if self.plx_fac.shape != self.t.shape:
            self.plx_fac = np.broadcast_to(self.plx_fac, self.t.shape)
        if self.err.shape != self.x.shape:
            self.err = np.broadcast_to(self.err, self.x.shape)

        self.t_canonical = self.unit_system.convert_to_canonical("t", self.t)
        self.x_canonical = self.unit_system.convert_to_canonical("x", self.x)
        self.err_canonical = self.unit_system.convert_to_canonical("err", self.err)

        if ref_epoch is None:
            self.ref_epoch = np.mean(self.t)
        else:
            self.ref_epoch = ref_epoch
        self.ref_epoch_canonical = self.unit_system.convert_to_canonical("t", self.ref_epoch)

        self.instrument = "Gaia"
        self.band = band
        
        
    @property
    def dof(self):
        """
        Returns the degrees of freedom of the data.
        """
        return len(self.t_canonical)


    def chi2(self, orbit: Orbit,jitter=None):
        model_x = self.model_prediction(orbit)
        if jitter is not None:
            total_err = np.sqrt(self.err_canonical**2 + jitter**2)
        else:
            total_err = self.err_canonical
        chi2 = np.sum(((self.x_canonical - model_x) / total_err) ** 2)
        return chi2

    def log_likelihood(self, orbit: Orbit,offset_names=None):
        offset_names = set() if offset_names is None else set(offset_names)
        model_x = self.model_prediction(orbit, offset_names=offset_names)

        residuals = self.x_canonical - model_x

        for jitter_name in ('astro_jitter',f'astro_Gaia_jitter'):
            if jitter_name in orbit.params:
                jitter = orbit.params[jitter_name]
                
                break
        else:
            jitter = None
            

        ln_like = _gaussian_log_likelihood(residuals, self.err_canonical, jitter)
        return ln_like

    def model_prediction(self, orbit: Orbit, offset_names=None):
        flux_name = flux_parameter(self.band)
        flux_ratio = orbit.params.get(flux_name) if flux_name is not None else None

        model_x = orbit.gaia_astrometry(
            self.t_canonical,
            self.spsi,
            self.cpsi,
            self.plx_fac,
            system=self.system,
            flux_ratio=flux_ratio,
        )
        return model_x + self._offset_value(
            orbit, f"astro_{self.instrument}_offset", offset_names
        )

    def has_astrometry(self) -> bool:
        return True

    def has_radial_velocity(self) -> bool:
        return False

    def _radial_velocity(self, orbit: Orbit):
        """Gaia 1D astrometry dataset has no radial velocity data."""
        return None

    def _astrometry(self, orbit: Orbit):
        system = getattr(self, 'system', None)
        params = orbit.derived_params
        model_x = self.model_prediction(orbit)

        #smooth orbit for plotting
        t_smooth = np.linspace(np.min(self.t_canonical),np.max(self.t_canonical),1000)

        Msmooth = 2 * np.pi / params['P'] * (t_smooth - params['Tp'])
        Esmooth = solve_kepler(Msmooth, params['e'])
        Xsmooth = np.cos(Esmooth) - params['e']
        Ysmooth = np.sqrt(1-params['e']**2)*np.sin(Esmooth)

        ra_orb = params[f'B{system}_ang']*Xsmooth + params[f'G{system}_ang']*Ysmooth
        dec_orb = params[f'A{system}_ang']*Xsmooth + params[f'F{system}_ang']*Ysmooth

        #--------position decomposition ---------
        res_1d = self.x_canonical - model_x

        ra_obs = res_1d * self.spsi
        dec_obs = res_1d * self.cpsi

        #pos for Tp
        ra_peri = params[f'B{system}_ang']*(1-params['e'])
        dec_peri = params[f'A{system}_ang']*(1-params['e'])


        #--------linear motion ---------

        plx_ra_smooth = np.interp(t_smooth,self.t_canonical,self.plx_fac*self.spsi)
        plx_dec_smooth = np.interp(t_smooth,self.t_canonical,self.plx_fac*self.cpsi)

        dt_smooth = t_smooth - params['Tepoch']

        ra_lin = params['dalpha_ang'] + params['mu_alpha_ang'] * dt_smooth + plx_ra_smooth * params['parallax']
        dec_lin = params['ddelta_ang'] + params['mu_delta_ang'] * dt_smooth + plx_dec_smooth * params['parallax']

        ra_full = ra_lin + ra_orb
        dec_full = dec_lin + dec_orb

        ra_sky = params['dalpha_ang'] + params['mu_alpha_ang']*t_smooth + params['parallax']*plx_ra_smooth + ra_orb
        dec_sky = params['ddelta_ang'] + params['mu_delta_ang']*t_smooth + params['parallax']*plx_dec_smooth + dec_orb    


        #--------orbital data points for plotting ---------
        
        M_data = 2 * np.pi / params['P'] * (self.t_canonical - params['Tp'])
        E_data = solve_kepler(M_data, params['e'])
        X_data = np.cos(E_data) - params['e']
        Y_data = np.sqrt(1-params['e']**2)*np.sin(E_data)
        
        ra_data_orb = params[f'B{system}_ang']*X_data + params[f'G{system}_ang']*Y_data
        dec_data_orb = params[f'A{system}_ang']*X_data + params[f'F{system}_ang']*Y_data
        ra_orb_obs = ra_data_orb + ra_obs
        dec_orb_obs = dec_data_orb + dec_obs

        dt_data = self.t_canonical - params['Tepoch']

        ra_sky_model_data = (
            params['dalpha_ang']
            + params['mu_alpha_ang'] * dt_data
            + params['parallax'] * self.plx_fac * self.spsi
            + ra_data_orb
        )

        dec_sky_model_data = (
            params['ddelta_ang']
            + params['mu_delta_ang'] * dt_data
            + params['parallax'] * self.plx_fac * self.cpsi
            + dec_data_orb
        )
        #---------- projected sky data points for plotting ---------
        ra_sky_data = ra_sky_model_data + ra_obs
        dec_sky_data = dec_sky_model_data + dec_obs
       
        return {
            "ra_obs": ra_obs,
            "dec_obs": dec_obs,
            "ra_orb": ra_orb,
            "dec_orb": dec_orb,
            "ra_orb_obs": ra_orb_obs,
            "dec_orb_obs": dec_orb_obs,
            "ra_lin": ra_lin,
            "dec_lin": dec_lin,
            "ra_full": ra_full,
            "dec_full": dec_full,
            "ra_sky": ra_sky,
            "dec_sky": dec_sky,
            "ra_peri": ra_peri,
            "dec_peri": dec_peri,
            "t_smooth": t_smooth,
            "ra_sky_data": ra_sky_data,
            "dec_sky_data": dec_sky_data
        }
        