"""Single liquid-phase glycol loop, using CoolProp's aqueous solution fits."""
from math import isfinite
from heat_transfer_mcp.errors import CalculationError

def rate_glycol_circuit(glycol: str, fraction_basis: str, fraction: float, inlet_K: float, outlet_K: float, pressure_Pa: float, mass_flow_kg_s: float | None=None, inlet_flow_m3_s: float | None=None, duty_magnitude_W: float | None=None) -> dict:
    """Rate a circulating stream or size flow for a positive heat duty magnitude.

    Specify exactly one rate or duty. Signed heat is positive for heating.
    Volume flow is evaluated at inlet conditions. Pressure is absolute.
    """
    from CoolProp.CoolProp import PropsSI
    inputs = [q for q in (mass_flow_kg_s, inlet_flow_m3_s, duty_magnitude_W) if q is not None]
    if len(inputs) != 1 or not isfinite(inputs[0]) or inputs[0] <= 0:
        raise CalculationError('invalid_glycol_flow', 'Specify one positive flow or duty.')
    if inlet_K == outlet_K:
        raise CalculationError('zero_temperature_change', 'Supply distinct endpoint temperatures.')
    prefix = {'volume': 'A', 'mass': 'M'}[fraction_basis]
    code = prefix + {'ethylene': 'EG', 'propylene': 'PG'}[glycol]
    fluid = f'INCOMP::{code}[{fraction}]'
    try:

        def prop(key, temp):
            return PropsSI(key, 'T', temp, 'P', pressure_Pa, fluid)
        freeze = prop('T_freeze', 300.0)
        if min(inlet_K, outlet_K) <= freeze:
            raise CalculationError('glycol_freezing', 'Both endpoints must exceed the freezing point.')
        rho = prop('D', inlet_K)
        delta = prop('H', outlet_K) - prop('H', inlet_K)
    except ValueError as exc:
        raise CalculationError('unsupported_glycol_state', 'Check the CoolProp liquid range and pressure.') from exc
    if not all((isfinite(v) for v in (freeze, rho, delta))) or rho <= 0 or delta * (outlet_K - inlet_K) <= 0:
        raise CalculationError('invalid_glycol_properties', 'Check endpoint fluid properties.')
    mass = mass_flow_kg_s
    if inlet_flow_m3_s is not None:
        mass = inlet_flow_m3_s * rho
    elif duty_magnitude_W is not None:
        mass = duty_magnitude_W / abs(delta)
    return {'fluid': fluid, 'freezing_K': freeze, 'freezing_margin_K': min(inlet_K, outlet_K) - freeze, 'inlet_density_kg_m3': rho, 'enthalpy_change_J_kg': delta, 'mass_flow_kg_s': mass, 'inlet_flow_m3_s': mass / rho, 'signed_duty_W': mass * delta, 'limits': 'Single-phase constant pressure. Check actual formulation, inhibitors, freezing allowance and pump limits.'}
