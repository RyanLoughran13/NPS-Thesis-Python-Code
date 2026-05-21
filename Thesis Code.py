# -*- coding: utf-8 -*-
"""
CA_CFAR_Detector.pyt
====================
Python Toolbox for ArcGIS Pro 3.x

Performs Cell-Averaging Constant False Alarm Rate (CA-CFAR) detection on
single-band SAR amplitude imagery (GeoTIFF).  Produces a binary raster
where 1 = detection and NoData = no detection.

Drop this .pyt file into any folder visible in your ArcGIS Pro Catalog
and double-click the tool to run it.

Dependencies (all ship with ArcGIS Pro):
    arcpy, numpy, scipy

Author:  Ryan Loughran — Naval Postgraduate School
AI Disclosure: Coded with assistance from Anthropic Claude Opus 4.7
Created: 2026
"""

import math
import arcpy
import numpy as np
from scipy.ndimage import convolve
from scipy.special import erfcinv


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  TOOLBOX DEFINITION                                                ║
# ╚══════════════════════════════════════════════════════════════════════╝

class Toolbox:
    def __init__(self):
        self.label = "CA-CFAR Detector"
        self.alias = "cacfar"
        self.tools = [CACFARDetector]


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  TOOL DEFINITION                                                   ║
# ╚══════════════════════════════════════════════════════════════════════╝

class CACFARDetector:
    """
    Cell-Averaging CFAR anomaly detector for SAR imagery.

    For every pixel (the Cell Under Test), the algorithm estimates local
    clutter statistics from a surrounding annular training window —
    separated from the CUT by a guard band — and sets an adaptive
    detection threshold.  Two statistical models are available:

        Classic CA-CFAR  (exponential / Rayleigh clutter)
            T  =  α · μ
            α  =  N · (Pfa^{-1/N} − 1)

        Two-Parameter CFAR  (Gaussian clutter)
            T  =  μ  +  α · σ
            α  =  √2 · erfc⁻¹(2 · Pfa)

    A pixel whose value exceeds its local threshold is marked as a
    DETECTION (1); all others become NoData in the output.
    """

    def __init__(self):
        self.label = "CA-CFAR Detector"
        self.description = (
            "Applies Cell-Averaging Constant False Alarm Rate (CA-CFAR) "
            "detection to a single-band SAR amplitude raster.  Outputs a "
            "binary raster: 1 = detection, NoData = no detection."
        )
        self.canRunInBackground = True

    # ── parameter definitions ──────────────────────────────────────────

    def getParameterInfo(self):

        p_input = arcpy.Parameter(
            displayName="Input SAR Raster",
            name="in_raster",
            datatype="DERasterDataset",
            parameterType="Required",
            direction="Input",
        )

        p_output = arcpy.Parameter(
            displayName="Output Detection Raster",
            name="out_raster",
            datatype="DERasterDataset",
            parameterType="Required",
            direction="Output",
        )

        p_guard = arcpy.Parameter(
            displayName="Guard-Band Radius (cells)",
            name="guard_radius",
            datatype="GPLong",
            parameterType="Required",
            direction="Input",
        )
        p_guard.value = 3

        p_train = arcpy.Parameter(
            displayName="Training-Window Radius (cells)",
            name="training_radius",
            datatype="GPLong",
            parameterType="Required",
            direction="Input",
        )
        p_train.value = 12

        p_pfa = arcpy.Parameter(
            displayName="Probability of False Alarm (Pfa)",
            name="pfa",
            datatype="GPDouble",
            parameterType="Required",
            direction="Input",
        )
        p_pfa.value = 1e-6

        p_model = arcpy.Parameter(
            displayName="Clutter Model",
            name="clutter_model",
            datatype="GPString",
            parameterType="Required",
            direction="Input",
        )
        p_model.filter.type = "ValueList"
        p_model.filter.list = [
            "Classic CA-CFAR (exponential)",
            "Two-Parameter CFAR (Gaussian)",
        ]
        p_model.value = "Two-Parameter CFAR (Gaussian)"

        p_power = arcpy.Parameter(
            displayName="Convert Amplitude to Power (square values)",
            name="to_power",
            datatype="GPBoolean",
            parameterType="Required",
            direction="Input",
        )
        p_power.value = True

        return [p_input, p_output, p_guard, p_train, p_pfa, p_model, p_power]

    # ── validation ─────────────────────────────────────────────────────

    def updateParameters(self, params):
        return

    def updateMessages(self, params):
        # Guard radius must be at least 1
        if params[2].altered and params[2].value is not None:
            if params[2].value < 1:
                params[2].setErrorMessage("Guard radius must be at least 1.")

        # Training radius must be at least 2
        if params[3].altered and params[3].value is not None:
            if params[3].value < 2:
                params[3].setErrorMessage(
                    "Training radius must be at least 2 to have enough "
                    "cells for meaningful statistics."
                )

        # Training must be larger than guard
        if (params[2].altered or params[3].altered) and \
                params[2].value is not None and params[3].value is not None:
            if params[3].value <= params[2].value:
                params[3].setErrorMessage(
                    "Training radius must be larger than the guard radius."
                )

        # Pfa must be a tiny positive number
        if params[4].altered and params[4].value is not None:
            pfa = params[4].value
            if pfa <= 0 or pfa >= 1:
                params[4].setErrorMessage("Pfa must be between 0 and 1 (exclusive).")
            elif pfa > 0.01:
                params[4].setWarningMessage(
                    "A Pfa above 0.01 will produce a large number of false detections."
                )

        # Warn if input is multiband
        if params[0].altered and params[0].value is not None:
            try:
                desc = arcpy.Describe(params[0].valueAsText)
                if hasattr(desc, "bandCount") and desc.bandCount > 1:
                    params[0].setWarningMessage(
                        f"This raster has {desc.bandCount} bands. "
                        "Only the first band will be processed."
                    )
            except Exception:
                pass

        return

    def isLicensed(self):
        try:
            if arcpy.CheckExtension("Spatial") != "Available":
                return False
        except Exception:
            return False
        return True

    # ── execution ──────────────────────────────────────────────────────

    def execute(self, params, messages):
        in_raster_path = params[0].valueAsText
        out_raster_path = params[1].valueAsText
        guard_radius = int(params[2].value)
        training_radius = int(params[3].value)
        pfa = float(params[4].value)
        model_choice = params[5].valueAsText
        to_power = bool(params[6].value)

        use_gaussian = "Gaussian" in model_choice

        _run_ca_cfar(
            in_raster_path,
            out_raster_path,
            guard_radius,
            training_radius,
            pfa,
            use_gaussian,
            to_power,
        )

    def postExecute(self, params):
        return


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  CORE PROCESSING FUNCTIONS                                        ║
# ╚══════════════════════════════════════════════════════════════════════╝

def _build_kernel(guard_radius: int, training_radius: int):
    """
    Construct the 2-D CA-CFAR convolution kernel.

    Returns a square float32 array of ones with a zeroed-out center
    block covering the Cell Under Test and its guard band.

    Parameters
    ----------
    guard_radius : int
        Guard cells on each side of the CUT.
    training_radius : int
        Training cells beyond the guard band.

    Returns
    -------
    kernel : ndarray, shape (W, W) where W = 2*(guard + training) + 1
    n_training : int
        Count of non-zero cells in the kernel.
    """
    win_r = guard_radius + training_radius
    win_size = 2 * win_r + 1
    center = win_r

    kernel = np.ones((win_size, win_size), dtype=np.float32)

    # Zero out the guard region and CUT
    g0 = center - guard_radius
    g1 = center + guard_radius + 1
    kernel[g0:g1, g0:g1] = 0.0

    n_training = int(kernel.sum())
    return kernel, n_training


def _alpha_exponential(pfa: float, n: int) -> float:
    """
    Threshold factor for classic CA-CFAR under exponential clutter.

        α = N · (Pfa^{-1/N} − 1)

    where N is the number of training cells.
    """
    return n * (pfa ** (-1.0 / n) - 1.0)


def _alpha_gaussian(pfa: float) -> float:
    """
    Threshold factor for two-parameter CFAR under Gaussian clutter.

        α = √2 · erfc⁻¹(2 · Pfa)

    Equivalent to the inverse standard-normal quantile at (1 − Pfa).
    """
    return math.sqrt(2.0) * float(erfcinv(2.0 * pfa))


def _run_ca_cfar(
        in_path: str,
        out_path: str,
        guard_radius: int,
        training_radius: int,
        pfa: float,
        use_gaussian: bool,
        to_power: bool,
):
    """
    End-to-end CA-CFAR pipeline:  load → process → save.
    """
    arcpy.env.overwriteOutput = True
    arcpy.CheckOutExtension("Spatial")

    try:
        # ─── 1.  LOAD ─────────────────────────────────────────────────
        arcpy.SetProgressor("step", "CA-CFAR Detection", 0, 7, 1)
        arcpy.SetProgressorLabel("Reading input raster...")

        in_raster = arcpy.Raster(in_path)

        # Describe to check band count and pixel type
        desc = arcpy.Describe(in_path)
        arcpy.AddMessage(f"Input: {desc.baseName}")
        arcpy.AddMessage(
            f"  Dimensions : {in_raster.width} x {in_raster.height}"
        )
        arcpy.AddMessage(f"  Pixel type : {desc.pixelType}")
        arcpy.AddMessage(
            f"  Cell size  : {in_raster.meanCellWidth:.6f} x "
            f"{in_raster.meanCellHeight:.6f}"
        )

        # Read first (or only) band into a numpy array
        nodata_val = in_raster.noDataValue
        arr = arcpy.RasterToNumPyArray(in_raster).astype(np.float32)

        # Build a validity mask so we can suppress NoData regions later
        if nodata_val is not None:
            valid = arr != np.float32(nodata_val)
            arr[~valid] = 0.0
        else:
            valid = np.ones(arr.shape, dtype=bool)

        arcpy.SetProgressorPosition(1)

        # ─── 2.  OPTIONAL POWER CONVERSION ────────────────────────────
        arcpy.SetProgressorLabel("Preparing pixel values...")

        if to_power:
            arcpy.AddMessage("  Converting amplitude → power (squaring).")
            np.square(arr, out=arr)

        arcpy.SetProgressorPosition(2)

        # ─── 3.  BUILD KERNEL ─────────────────────────────────────────
        arcpy.SetProgressorLabel("Building CFAR kernel...")

        kernel, n_train = _build_kernel(guard_radius, training_radius)

        arcpy.AddMessage(
            f"  Kernel size     : {kernel.shape[0]} x {kernel.shape[0]}"
        )
        arcpy.AddMessage(f"  Training cells  : {n_train}")

        arcpy.SetProgressorPosition(3)

        # ─── 4.  COMPUTE THRESHOLD FACTOR ─────────────────────────────
        arcpy.SetProgressorLabel("Computing threshold factor...")

        if use_gaussian:
            alpha = _alpha_gaussian(pfa)
            arcpy.AddMessage("  Model  : Two-Parameter CFAR (Gaussian)")
        else:
            alpha = _alpha_exponential(pfa, n_train)
            arcpy.AddMessage("  Model  : Classic CA-CFAR (exponential)")

        arcpy.AddMessage(f"  Pfa    : {pfa:.2e}")
        arcpy.AddMessage(f"  Alpha  : {alpha:.6f}")

        arcpy.SetProgressorPosition(4)

        # ─── 5.  LOCAL STATISTICS VIA CONVOLUTION ─────────────────────
        arcpy.SetProgressorLabel("Computing local clutter statistics...")

        # Local mean:  E[X] = Σ(training cells) / N
        local_sum = convolve(arr, kernel, mode="constant", cval=0.0)
        local_mean = local_sum / n_train

        if use_gaussian:
            # Also need local standard deviation:
            # Var(X) = E[X²] − (E[X])²
            local_sum_sq = convolve(
                np.square(arr), kernel, mode="constant", cval=0.0
            )
            variance = np.maximum(
                0.0, (local_sum_sq / n_train) - np.square(local_mean)
            )
            local_std = np.sqrt(variance)

            # Threshold = μ + α·σ
            threshold = local_mean + alpha * local_std
        else:
            # Threshold = α · μ
            threshold = alpha * local_mean

        arcpy.SetProgressorPosition(5)

        # ─── 6.  APPLY THRESHOLD ──────────────────────────────────────
        arcpy.SetProgressorLabel("Applying detection threshold...")

        detections = (arr > threshold).astype(np.uint8)

        # Zero out the border region where the kernel could not be fully
        # applied — these pixels have unreliable statistics.
        border = guard_radius + training_radius
        detections[:border, :] = 0
        detections[-border:, :] = 0
        detections[:, :border] = 0
        detections[:, -border:] = 0

        # Suppress anything that fell in a NoData region of the input
        detections[~valid] = 0

        n_det = int(detections.sum())
        n_total = int(valid.sum())
        arcpy.AddMessage(
            f"  Detections : {n_det:,} pixels "
            f"out of {n_total:,} valid pixels "
            f"({100 * n_det / max(n_total, 1):.4f}%)"
        )

        arcpy.SetProgressorPosition(6)

        # ─── 7.  SAVE OUTPUT ──────────────────────────────────────────
        arcpy.SetProgressorLabel("Saving output raster...")

        # Build the output raster from the numpy array, preserving the
        # spatial properties of the input.
        out_raster = arcpy.NumPyArrayToRaster(
            detections,
            lower_left_corner=arcpy.Point(
                in_raster.extent.XMin, in_raster.extent.YMin
            ),
            x_cell_size=in_raster.meanCellWidth,
            y_cell_size=in_raster.meanCellHeight,
            value_to_nodata=0,
        )

        out_raster.save(out_path)

        # Apply the same coordinate system as the input
        arcpy.management.DefineProjection(out_path, in_raster.spatialReference)

        arcpy.SetProgressorPosition(7)
        arcpy.ResetProgressor()
        arcpy.AddMessage(f"\nOutput saved to: {out_path}")

    except arcpy.ExecuteError:
        arcpy.AddError(arcpy.GetMessages(2))
    except Exception as exc:
        arcpy.AddError(f"Processing failed: {exc}")
        raise
    finally:
        arcpy.CheckInExtension("Spatial")


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  STANDALONE ENTRY POINT                                            ║
# ║                                                                    ║
# ║  Run this file directly (outside the ArcGIS tool dialog) by        ║
# ║  editing the paths and parameters below, then executing from the   ║
# ║  ArcGIS Pro Python window or an IDE with arcpy available.          ║
# ╚══════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    INPUT_RASTER = r"clip.tif"
    OUTPUT_RASTER = r"CFAR_Detections.tif"

    GUARD_RADIUS = 1  # cells on each side of the CUT
    TRAINING_RADIUS = 8  # cells beyond the guard band
    PFA = 1e-15  # probability of false alarm
    GAUSSIAN_MODEL = True  # True = two-parameter; False = classic
    TO_POWER = True  # square amplitude values before detection

    _run_ca_cfar(
        in_path=INPUT_RASTER,
        out_path=OUTPUT_RASTER,
        guard_radius=GUARD_RADIUS,
        training_radius=TRAINING_RADIUS,
        pfa=PFA,
        use_gaussian=GAUSSIAN_MODEL,
        to_power=TO_POWER,
    )