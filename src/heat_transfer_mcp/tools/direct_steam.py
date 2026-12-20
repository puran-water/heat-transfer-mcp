"""Steady direct-contact heating with full condensation, on a water basis."""
from heat_transfer_mcp.errors import CalculationError

def rate_direct_steam_heating(feed_kg_s: float, inlet_K: float, target_K: float, liquid_pressure_Pa: float, steam_pressure_Pa: float, steam_quality: float, delivery_loss_Pa: float, heat_loss_W: float) -> dict:
    """Solve steam consumption and dilution for subcooled water at constant pressure."""
    from CoolProp.CoolProp import PropsSI
    available = steam_pressure_Pa - delivery_loss_Pa - liquid_pressure_Pa
    if available <= 0:
        raise CalculationError('invalid_steam_state', 'Supply pressure must exceed local liquid pressure plus delivery losses.')
    if not 273.16 <= inlet_K < target_K:
        raise CalculationError('invalid_steam_state', 'Use liquid water at or above 273.16 K and a higher target temperature.')
    boiling = PropsSI('T', 'P', liquid_pressure_Pa, 'Q', 0, 'Water')
    if target_K >= boiling:
        raise CalculationError('invalid_steam_state', 'Target must be below saturation at local liquid pressure for full condensation.')
    h_in = PropsSI('Hmass', 'P', liquid_pressure_Pa, 'T', inlet_K, 'Water')
    h_out = PropsSI('Hmass', 'P', liquid_pressure_Pa, 'T', target_K, 'Water')
    h_steam = PropsSI('Hmass', 'P', steam_pressure_Pa, 'Q', steam_quality, 'Water')
    if h_steam <= h_out:
        raise CalculationError('invalid_steam_state', 'Increase steam enthalpy or lower the target temperature.')
    duty = feed_kg_s * (h_out - h_in)
    steam = (duty + heat_loss_W) / (h_steam - h_out)
    outlet = feed_kg_s + steam
    return {'steam_supply_kg_s': steam, 'outlet_kg_s': outlet, 'process_duty_W': duty, 'heat_loss_W': heat_loss_W, 'conserved_solute_mass_fraction_ratio': feed_kg_s / outlet, 'available_injector_dp_Pa': available, 'outlet_subcooling_K': boiling - target_K, 'basis': 'CoolProp Water, adiabatic delivery, complete condensation, steady mixing.', 'limits': 'Confirm injector flow, minimum differential and turndown with supplier. No flashing, noncondensables, steam escape or slurry property corrections.'}
