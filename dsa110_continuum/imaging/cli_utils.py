"""Utility functions for imaging CLI."""

import logging
from pathlib import Path

import numpy as np


from dsa110_continuum.adapters import casa_tables as casatables

table = casatables.table if casatables is not None else None  # noqa: N816

from dsa110_continuum.imaging.masks import (
    beam_shape_erode,
    minimum_absolute_clip,
)

LOG = logging.getLogger(__name__)

from dsa110_continuum.imaging.masks import (  # noqa: E402
    prepare_cleaning_mask,
)


def detect_datacolumn(ms_path: str) -> str:
    """Choose datacolumn for tclean.

    Preference order:
    - Use CORRECTED_DATA if present and contains any non-zero values.
    - Otherwise fall back to DATA.

    **CRITICAL SAFEGUARD**: If CORRECTED_DATA column exists but is unpopulated
    (all zeros), this indicates calibration was attempted but failed. In this case,
    we FAIL rather than silently falling back to DATA to prevent imaging uncalibrated
    data when calibration was expected.

    This avoids the common pitfall where applycal didn't populate
    CORRECTED_DATA (all zeros) and tclean would produce blank images.

    Parameters
    ----------
    """
    try:
        with table(ms_path, readonly=True) as t:
            cols = set(t.colnames())
            if "CORRECTED_DATA" in cols:
                try:
                    total = t.nrows()
                    if total <= 0:
                        # Empty MS - can't determine, but CORRECTED_DATA exists
                        # so calibration was attempted, fail to be safe
                        raise RuntimeError(
                            f"CORRECTED_DATA column exists but MS has zero rows: {ms_path}. "
                            f"Calibration appears to have been attempted but failed. "
                            f"Cannot proceed with imaging."
                        )
                    # Sample up to 8 evenly spaced windows of up to 2048 rows
                    windows = 8
                    block = 2048
                    indices = []
                    for i in range(windows):
                        start_idx = int(i * total / max(1, windows))
                        indices.append(max(0, start_idx - block // 2))

                    found_nonzero = False
                    for start in indices:
                        n = min(block, total - start)
                        if n <= 0:
                            continue
                        cd = t.getcol("CORRECTED_DATA", start, n)
                        flags = t.getcol("FLAG", start, n)
                        # Check unflagged data
                        unflagged = cd[~flags]
                        if len(unflagged) > 0 and np.count_nonzero(np.abs(unflagged) > 1e-10) > 0:
                            found_nonzero = True
                            break

                    if found_nonzero:
                        return "corrected"
                    else:
                        # CORRECTED_DATA exists but is all zeros - calibration failed
                        raise RuntimeError(
                            f"CORRECTED_DATA column exists but appears unpopulated in {ms_path}. "
                            f"Calibration appears to have been attempted but failed (all zeros). "
                            f"Cannot proceed with imaging uncalibrated data. "
                            f"Please verify calibration was applied successfully using: "
                            f"python -m dsa110_continuum.calibration.cli apply --ms {ms_path}"
                        )
                except RuntimeError:
                    raise  # Re-raise our errors
                except Exception as e:
                    # Other exceptions - be safe and fail
                    raise RuntimeError(
                        f"Error checking CORRECTED_DATA in {ms_path}: {e}. "
                        f"Cannot determine if calibration was applied. Cannot proceed."
                    ) from e
            # CORRECTED_DATA doesn't exist - calibration never attempted, fall back to DATA
            return "data"
    except RuntimeError:
        raise  # Re-raise our errors
    except Exception as e:
        # Other exceptions - be safe and fail
        raise RuntimeError(
            f"Error accessing MS {ms_path}: {e}. Cannot determine calibration status. Cannot proceed."
        ) from e


def _cell_from_uv(umax_m: float, freq_hz: float) -> float:
    """Return 1/5 of 0.5 * lambda / umax in arcsec, clipped to [0.1, 60]."""
    if not (np.isfinite(umax_m) and umax_m > 0 and np.isfinite(freq_hz) and freq_hz > 0):
        raise RuntimeError(f"invalid umax ({umax_m} m) or frequency ({freq_hz} Hz)")
    theta_rad = 0.5 * (299_792_458.0 / freq_hz) / umax_m
    return float(max(0.1, min(60.0, np.degrees(theta_rad) * 3600.0 / 5.0)))


def _uv_groups_daskms(ms_path: str) -> tuple[float, list[int]]:
    """Return max |u| in metres and the DATA_DESC_ID of each (field, data description) group."""
    from daskms import xds_from_ms  # type: ignore[import]

    umax = 0.0
    ddids = []
    for ds in xds_from_ms(ms_path, columns=["UVW", "DATA"]):
        uvw = np.asarray(ds.UVW.data.compute())
        umax = max(umax, float(np.nanmax(np.abs(uvw[:, 0]))))
        ddids.append(int(ds.attrs["DATA_DESC_ID"]))
    return umax, ddids


def _uv_groups_casa(ms_path: str) -> tuple[float, list[int]]:
    """Return the same values as :func:`_uv_groups_daskms`, read with CASA tables."""
    with table(ms_path, readonly=True) as main_tbl:
        if main_tbl.nrows() == 0:
            raise RuntimeError("the main table has no rows")
        umax = float(np.nanmax(np.abs(main_tbl.getcol("UVW")[:, 0])))
        groups = np.column_stack([main_tbl.getcol("FIELD_ID"), main_tbl.getcol("DATA_DESC_ID")])
    return umax, np.unique(groups, axis=0)[:, 1].tolist()


def _mean_group_freq(ms_path: str, ddids: list[int]) -> float:
    """Average the mean channel frequency (Hz) of each group's spectral window."""
    with table(f"{ms_path}::DATA_DESCRIPTION", readonly=True) as dd:
        spw_ids = dd.getcol("SPECTRAL_WINDOW_ID")
    if any(not 0 <= ddid < len(spw_ids) for ddid in ddids):
        raise RuntimeError(f"DATA_DESC_ID values {ddids} do not fit {len(spw_ids)} descriptions")
    with table(f"{ms_path}::SPECTRAL_WINDOW", readonly=True) as spw:
        # Cell by cell: windows may have different channel counts
        freqs = [np.nanmean(spw.getcell("CHAN_FREQ", int(spw_ids[ddid]))) for ddid in ddids]
    return float(np.nanmean(freqs))


def default_cell_arcsec(ms_path: str) -> float:
    """Estimate cell size (arcsec) as a fraction of synthesized beam.

    Uses uv extents as proxy: theta ~ 0.5 * lambda / umax (radians).
    Returns 1/5 of theta in arcsec, clipped to [0.1, 60].

    Parameters
    ----------
    ms_path : str
        Path to the Measurement Set.

    Raises
    ------
    RuntimeError
        If the UV extent or frequency cannot be read with dask-ms or CASA.
    """
    try:
        try:
            umax, ddids = _uv_groups_daskms(ms_path)
        except (ImportError, OSError, RuntimeError, KeyError, ValueError) as exc:
            LOG.warning(
                "dask-ms could not read %s (%s); using CASA tables for cell size", ms_path, exc
            )
            umax, ddids = _uv_groups_casa(ms_path)
        return _cell_from_uv(umax, _mean_group_freq(ms_path, ddids))
    except (OSError, RuntimeError, KeyError, ValueError) as exc:
        raise RuntimeError(
            f"Cannot determine cell size from {ms_path}: {exc}. Set cell_arcsec explicitly."
        ) from exc


# Masking Utilities
# Functions imported from dsa110_continuum.imaging.masks to avoid duplication


def prepare_cleaning_mask(
    fits_mask: Path | None,
    target_mask: Path | None = None,
    galvin_clip_mask: Path | None = None,
    galvin_box_size: int = 100,
    galvin_adaptive_depth: int = 3,
    erode_beam_shape: bool = False,
) -> Path | None:
    """Prepare a cleaning mask by combining optional target mask, adaptive clip mask,
    and beam erosion.

    Parameters
    ----------
    fits_mask :
        Path to input FITS mask (modified in place or copied).
    target_mask :
        Optional path to mask to intersect with (AND).
    galvin_clip_mask :
        Optional path to image for adaptive clipping (minimum_absolute_clip).
    galvin_box_size :
        Box size for Galvin adaptive clip (default 100 pixels).
    galvin_adaptive_depth :
        Max iterations for adaptive subdivision (default 3).
    erode_beam_shape :
        Whether to erode mask by beam shape.
    fits_mask: Optional[Path] :

    target_mask: Optional[Path] :
         (Default value = None)
    galvin_clip_mask: Optional[Path] :
         (Default value = None)

    Returns
    -------
        Path to the final prepared mask (same as fits_mask input).

    """
    from astropy.io import fits

    if fits_mask is None:
        return None

    # Use str conversion for Path compatibility
    mask_path = Path(fits_mask).absolute()
    if not mask_path.exists():
        LOG.warning(f"Mask file not found: {mask_path}")
        return None

    try:
        # Load mask
        with fits.open(mask_path) as hdul:
            header = hdul[0].header
            mask_data = hdul[0].data
            # Handle dimensions
            if mask_data.ndim == 4:
                mask_array = mask_data[0, 0, :, :]
            elif mask_data.ndim == 3:
                mask_array = mask_data[0, :, :]
            else:
                mask_array = mask_data

        # Adaptive clipping
        if galvin_clip_mask is not None:
            clip_path = Path(galvin_clip_mask).absolute()
            if clip_path.exists():
                try:
                    with fits.open(clip_path) as hdul_clip:
                        clip_data = hdul_clip[0].data
                        if clip_data.ndim == 4:
                            clip_array = clip_data[0, 0, :, :]
                        elif clip_data.ndim == 3:
                            clip_array = clip_data[0, :, :]
                        else:
                            clip_array = clip_data

                    # Apply Galvin clip
                    mask_array = minimum_absolute_clip(
                        clip_array,
                        box_size=galvin_box_size,
                        adaptive_max_depth=galvin_adaptive_depth,
                    )
                    LOG.info(
                        f"Applied Galvin adaptive clip using {clip_path} (box_size={galvin_box_size}, depth={galvin_adaptive_depth})"
                    )
                except Exception as e:
                    LOG.warning(f"Failed to apply Galvin clip from {clip_path}: {e}")
            else:
                LOG.warning(f"Galvin clip mask file not found: {clip_path}")

        # Erode the beam shape
        if erode_beam_shape:
            mask_array = beam_shape_erode(
                mask=mask_array,
                fits_header=header,
            )

        # Remove user-specified region from mask by selecting pixels
        # that are in mask_array but not in target_mask (Intersection)
        if target_mask is not None:
            target_path = Path(target_mask).absolute()
            if target_path.exists():
                with fits.open(target_path) as hdul_target:
                    target_data = hdul_target[0].data
                    if target_data.ndim == 4:
                        target_array = target_data[0, 0, :, :]
                    elif target_data.ndim == 3:
                        target_array = target_data[0, :, :]
                    else:
                        target_array = target_data

                # Ensure shapes match
                if target_array.shape == mask_array.shape:
                    mask_array = np.logical_and(mask_array, target_array)
                else:
                    LOG.warning(
                        f"Target mask shape {target_array.shape} mismatch with mask {mask_array.shape}"
                    )

        # Save updated mask (in place update)
        with fits.open(mask_path, mode="update") as hdul:
            # Update data while preserving dimensions
            if hdul[0].data.ndim == 4:
                hdul[0].data[0, 0, :, :] = mask_array.astype(hdul[0].data.dtype)
            elif hdul[0].data.ndim == 3:
                hdul[0].data[0, :, :] = mask_array.astype(hdul[0].data.dtype)
            else:
                hdul[0].data = mask_array.astype(hdul[0].data.dtype)

            hdul.flush()

        return mask_path

    except Exception as e:
        LOG.error(f"Failed to prepare cleaning mask: {e}")
        return None
