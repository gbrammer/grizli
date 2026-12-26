import os

# To read s3 / http directly in roman_datamodels:
# $ pip install fsspec requests aiohttp s3fs
#
# >>> import roman_datamodels as rdm
# >>> dm = rdm.open("s3://stpubdata/roman/public/1089/L2/r0108903032001006001_0001_wfi08_f106_cal.asdf")
# >>> dm = rdm.open("https://mast.stsci.edu/search/roman/api/v0.1/retrieve_product?product_name=r01091_p_v01008001001002_152p03x74y50_f158%2Fr01091_p_v01008001001002_152p03x74y50_f158_coadd.asdf")

os.environ["CRDS_SERVER_URL"] = "https://roman-crds.stsci.edu"

import numpy as np
import yaml
from tqdm import tqdm
import matplotlib.pyplot as plt

import romancal.skycell.match as skm
from romancal.flux import FluxStep
from romancal.skymatch import SkyMatchStep
from romancal.outlier_detection import OutlierDetectionStep
from romancal.resample import ResampleStep

import roman_datamodels

from astroquery.mast import MastMissions
import astropy.wcs as pywcs
import astropy.io.fits as pyfits
import astropy.table

import sregion
import unik

# missions = MastMissions(mission="roman_wfi")

import logging
QUIET_LEVEL = logging.WARNING

#
# logger = logging.getLogger()
# logger.setLevel(logging.INFO)

def set_quiet_logging(level=QUIET_LEVEL, remove_handler_names=['stpipe']):
    """
    Remove root logging set by `stpipe`

    Parameters
    ----------
    level : int
        Logging level to be passed to `logging.root.setLevel`.

    remove_handler_names : list of strings
        Hander names to remove from `logging.root`

    """
    logging.root.setLevel(level)
    pops = []

    for i, handler in enumerate(logging.root.handlers):
        try:
            if handler.log.name in remove_handler_names:
                pops.append(i)
        except AttributeError:
            continue

    for i in pops[::-1]:
        logging.root.handlers.pop(i)


def get_roman_path(obs_id, extension="_cal.asdf", level="L2", use_http_product=False, **kwargs):
    """
    Get S3 path for a Roman obs_id
    """
    prog = int(obs_id[1:6])
    if os.path.exists("/s3mnt/stpubdata/roman"):
        filepath = f"/s3mnt/stpubdata/roman/public/{prog}/{level}/{obs_id}{extension}"
        if os.path.exists(filepath):
            return filepath

    if os.path.exists(os.path.join("HOME", "roman-notebooks")):
        filepath = f"s3://stpubdata/roman/public/{prog}/{level}/{obs_id}{extension}"
    elif use_http_product:
        filepath = f"https://mast.stsci.edu/search/roman/api/v0.1/retrieve_product?product_name={obs_id}%2F{obs_id}{extension}"
    else:
        filepath = f"https://s3.amazonaws.com/stpubdata/roman/public/{prog}/{level}/{obs_id}{extension}"

    return filepath


def destripe(dm, thresholds=[[200, 128], [100, 64], [50, 32]], final_threshold=10, sep_threshold=2, max_image_fraction=0.2, **kwargs):
    import scipy.ndimage as nd
    from skimage.morphology import isotropic_dilation
    import sep

    badpix = dm.dq & (129) > 0
    sn = (dm.data - np.nanmedian(dm.data[~badpix])) / dm.err
    # plt.imshow(sn, vmin=0, vmax=100)

    for sn_threshold, dilate in thresholds:
        msk = (sn > sn_threshold) & (dm.dq & 1 == 0)
        msk = isotropic_dilation(nd.binary_opening(msk), dilate)
        if msk.sum() < max_image_fraction * msk.size:
            badpix |= msk

    xrows = np.nanmedian(dm.data * np.nan**badpix, axis=1)
    xcols = np.nanmedian((dm.data - xrows[:, None]) * np.nan**badpix, axis=0)

    model = xrows[:, None] + xcols[None, :]

    sn = (dm.data - model) / dm.err
    msk = (sn > final_threshold) & (dm.dq & 1 == 0)
    if msk.sum() < max_image_fraction * msk.size:
        badpix |= msk

    rows = np.nanmedian(dm.data * np.nan**badpix, axis=1)
    cols = np.nanmedian((dm.data - rows[:, None]) * np.nan**badpix, axis=0)
    model = rows[:, None] + cols[None, :]

    if sep_threshold is not None:
        try:
            sep_result = sep.extract(
                (dm.data - model).astype(np.float32),
                sep_threshold,
                err=dm.err.astype(np.float32),
                clean=True,
                segmentation_map=True
            )
            seg_mask = sep_result[1] > 0
            if seg_mask.sum() < max_image_fraction * seg_mask.size:
                badpix |= seg_mask

                rows = np.nanmedian(dm.data * np.nan**badpix, axis=1)
                cols = np.nanmedian(
                    (dm.data - rows[:, None]) * np.nan**badpix, axis=0
                )
        except:
            print(f"sep(threshold={sep_threshold}) failed")

    dm.data -= rows[:, None] + cols[None, :]

    # Table
    tab = astropy.table.Table()
    tab["rows"] = rows.astype(np.float32)
    tab["cols"] = cols.astype(np.float32)
    tab.meta["NTHRESH"] = len(thresholds)
    tab.meta["FILE"] = dm.meta.filename

    for i, (sn_i, dilate_i) in enumerate(thresholds):
        tab.meta[f"SNLEVEL{i}"] = sn_i
        tab.meta[f"DILATE{i}"] = dilate

    tab.meta["SNFINAL"] = final_threshold
    tab.meta["MASKFRAC"] = badpix.sum() / badpix.size

    destripe_file = dm.meta.filename.replace("_cal.asdf", "_destripe.fits")
    if not destripe_file.endswith("destripe.fits"):
        destripe_file = dm.meta.filename + ".destripe.fits"

    print(destripe_file)
    tab.write(destripe_file, overwrite=True)

import os


def get_tile_gwcs(datamodels, pixscale=0.08):

    from gwcs.utils import fitswcs_linear
    from grizli.aws import db
    from grizli import utils

    sr = []
    for dm in datamodels:
        wcs = pywcs.WCS(dm.meta.wcs.to_fits_sip(), relax=True)
        sr.append(utils.SRegion(wcs))

    crv = np.mean([s.centroid[0] for s in sr], axis=0)

    if 0:
        tile = db.SQL(
            f"""select * from mosaic_tiles
        order by SQRT(
            POWER((crval1 - {crv[0]}), 2) + POWER(crval2 - {crv[1]}, 2))
    limit 1"""
        )[0]

    else:
        tile = db.SQL(
            f"""select * from mosaic_tiles
        order by SQRT(
            POWER((crval1 - {crv[0]}) * COS({crv[1]} / 180 * 3.14159), 2)
            + POWER(crval2 - {crv[1]}, 2))
    limit 1"""
        )[0]

    htile, wtile = utils.make_wcsheader(
        tile["crval1"],
        tile["crval2"],
        size=tile["npix"] * 0.1 * 1.1,
        pixscale=pixscale,
        get_hdu=False,
    )

    corners = np.hstack([wtile.all_world2pix(*s.xy[0].T, 0) for s in sr])

    # Cutout from sky tile
    mi = corners.min(axis=1).astype(int) - 64
    ma = corners.max(axis=1).astype(int) + 64
    ma -= (ma - mi) % 4

    slx, sly = slice(mi[0], ma[0]), slice(mi[1], ma[1])

    wsl = pywcs.WCS(utils.get_wcs_slice_header(wtile, slx, sly))

    gwcs = fitswcs_linear(utils.to_header(wsl))

    result = {
        "tile": tile["tile"],
        "wcs": wsl,
        "gwcs": gwcs,
        "sr": sr,
        "wtile": wtile,
        "tile": tile,
    }

    return result


def basic_roman_pipeline(
    file_list,
    do_destripe=True,
    outlier_kwargs={},
    low_threshold=-5,
    OUTPUT_PATH="/home/brammer/RomanAssoc",
    gzip_output=".gz",
    save_weight=True,
    **kwargs,
):
    """
    Flux step
    """
    from grizli import utils

    dms = []
    for obs_id in file_list:
        print(f"Load datamodel {get_roman_path(obs_id)}")
        dms.append(roman_datamodels.open(get_roman_path(obs_id, **kwargs)))

    # FluxStep
    print("FluxStep")
    dms_flux = [FluxStep.call(dm) for dm in tqdm(dms)]
    for dm in dms:
        dm.close()

    if do_destripe:
        print("Destripe")
        for dm in dms_flux:
            destripe(dm)

    print("OutlierDetectionStep")
    outlier_result = OutlierDetectionStep.call(
        dms_flux,
        **outlier_kwargs,
    )

    # Extra badpix
    print("Extra (low) bad pixels")
    nbad = np.zeros(dms_flux[0].data.shape, dtype=int)

    for dm in dms_flux:
        mask = (dm.dq & (128 | 1)) == 0
        sn = dm.data / dm.err
        # plt.hist(sn[mask], bins=np.linspace(-20, 20, 128), log=True)
        low_pixels = mask & (sn < low_threshold)
        print(dm.meta.filename, low_pixels.sum())
        dm.dq[low_pixels] |= 128
        bad_i = (dm.dq & (128 | 1)) > 0
        nbad += bad_i

        bp_tab = astropy.table.Table()
        bp_tab.meta["FILENAME"] = dm.meta.filename
        bp_tab.meta["SHAPE0"] = bad_i.shape[0]
        bp_tab.meta["SHAPE1"] = bad_i.shape[1]
        bp_tab["idx"] = np.where(bad_i.flatten())[0].astype(np.uint32)

        bpix_file = dm.meta.filename.replace("_cal.asdf", "_bpix.fits")
        if not bpix_file.endswith("bpix.fits"):
            bpix_file = dm.meta.filename + ".bpix.fits"

        bp_tab.write(bpix_file, overwrite=True)


    most = (nbad > (len(dms_flux) - 3)) & (nbad < len(dms_flux)) & (nbad > 4)
    for dm in dms_flux:
        dm.dq[most] |= 128 | 1
        dm.dq[dm.dq & 128 > 0] |= 1

    # Output WCS on the DJA tile grid
    tile_wcs = get_tile_gwcs(dms_flux)
    print(f"Output WCS: tile={tile_wcs['tile']['tile']}")
    print(f"{tile_wcs['wcs']}")

    w = tile_wcs["wcs"]

    resample_kwargs = dict(
        output_shape=list(w.pixel_shape),
        crpix=w.wcs.crpix.tolist(),
        crval=w.wcs.crval.tolist(),
        pixel_scale=0.08,
        resample_on_skycell=False,
        pixfrac=0.75,
        rotation=0.0,
    )

    print("ResampleStep")
    resample_result = ResampleStep.call(
        outlier_result,
        **resample_kwargs,
    )

    ### Write the final products

    visit_prefix = dms_flux[0].meta.filename.split("_")[0]

    wcs_header = utils.to_header(tile_wcs["wcs"])

    wcs_header["TILE"] = tile_wcs['tile']['tile']
    
    wcs_header["EXPTIME"] = 0.0
    wcs_header["EXPSTART"] = dms_flux[0].meta.exposure["start_time"].mjd
    wcs_header["EXPEND"] = dms_flux[-1].meta.exposure["end_time"].mjd
    wcs_header["NFILES"] = len(dms_flux)

    for i, dm in enumerate(dms_flux):
        wcs_header["EXPTIME"] += dm.meta.exposure["exposure_time"]
        wcs_header[f"FILE{i:04d}"] = dm.meta.filename

    wcs_header["TELESCOP"] = "ROMAN"
    wcs_header["INSTRUME"] = "WFI"
    wcs_header["DETECTOR"] = dm.meta.instrument["detector"]

    wcs_header["FILTER"] = dm.meta.instrument["optical_element"]

    for meta in [
        dm.meta.ephemeris,
        dm.meta.observation,
        dm.meta.pointing,
        dm.meta.photometry,
    ]:

        for k in meta:
            if k in ["bam_quaternion", "quaternion"]:
                continue

            wcs_header[k] = meta[k]

    wcs_header["PHOTFNU"] = (
        dm.meta.photometry['conversion_megajanskys'] * 1.e-6
        / dm.meta.photometry['pixel_area']
    )

    img = pyfits.PrimaryHDU(header=wcs_header, data=resample_result.data)

    output_file = "{visit_prefix}_{detector}_{optical_element}_drz_sci.fits".format(
        visit_prefix=visit_prefix, **dms_flux[0].meta.instrument
    ).lower()

    full_filename = os.path.join(OUTPUT_PATH, output_file) + gzip_output
    print(f"Save to {full_filename}")
    img.writeto(full_filename, overwrite=True)

    if save_weight:
        print(f"Save to {full_filename} [wht]")
        img.data = resample_result.weight
        img.writeto(full_filename.replace("_sci.fits", "_wht.fits"), overwrite=True)

        print(f"Save to {full_filename} [err]")
        img.data = resample_result.err**2
        img.writeto(full_filename.replace("_sci.fits", "_var.fits"), overwrite=True)

    return full_filename


def run_one_assoc():
    
    import time
    import sys

    try:
        from grizli_roman import basic_roman_pipeline
    except:
        pass

    from grizli.aws import db

    assoc = None
    
    for arg in sys.argv:
        if arg.startswith("--assoc"):
            assoc = arg.split("=")[1]

    if assoc is None:
        assoc = db.SQL("SELECT assoc, status, count(*) from roman_assoc WHERE status = 0 group by assoc, status ORDER BY RANDOM() LIMIT 1")
    
        if len(assoc) == 0:
            print("nothing to do")
            return False

        assoc = assoc['assoc'][0]

    lockfile = f"roman-{assoc}.lock"
    with open(lockfile, "w") as fp:
        fp.write(time.ctime() + "\n")

    print(f"==================\n\n{time.ctime()}: Start {assoc}\n\n==================")
    
    db.execute(f"""
    UPDATE roman_assoc set status = 1, ctime = {time.time()}
    WHERE assoc = '{assoc}'
    """)

    rows = db.SQL(f"SELECT * from roman_assoc WHERE assoc = '{assoc}' ORDER BY exposure_number")

    obs_id_template = '{visit}_{exposure_number:04d}_{detector}_{filter}'
    file_list = [obs_id_template.format(**row).lower() for row in rows]

    final_file = basic_roman_pipeline(
        file_list,
        do_destripe=True,
        outlier_kwargs={},
        low_threshold=-5,
        OUTPUT_PATH="/GrizliImaging/",
        gzip_output=".gz",
        save_weight=True,
    )

    db.execute(f"""
    UPDATE roman_assoc set status = 2, ctime = {time.time()}
    WHERE assoc = '{assoc}'
    """)

    os.remove(lockfile)

    return True


def matched_exptime_map(ra, dec, size_arcmin=90, pixel_scale=10, sample_factor=2, filter='F129', keep_small=True, output_type='file', verbose=True):
    """
    Make an exposure time map by querying footprints from the exposure database
    
    Parameters
    ----------
    ref_file : str
        Reference mosaic file.  Needs a valid WCS and header keywords that can be
        parsed with `~grizli.utils.parse_filter_from_header`.
    
    sample_factor : int
        Undersampling factor
    
    keep_small : bool
        Store the output on the undersampled grid
    
    output_type : str
        Output behavior:
        
        - ``file`` write a file `ref_file.replace('sci.fits','exp.fits')` if 
          `ref_file.endswith('sci.fits*')`
        
        - ``hdu``: get a `~astropy.io.fits.ImageHDU` object
        
        - ``array``: return a 2D array
    
    Returns
    -------
    output : see ``output_type``
    
    Examples
    --------
    >>> hdu = roman.matched_exptime_map(35.5169711, -4.94733421, size_arcmin=300, pixel_scale=10, filter='F087')
    >>> imsh = plt.imshow(hdu.data * np.nan**(hdu.data == 0), cmap=cmap)
    >>> cb = plt.colorbar(imsh)
    
    """
    import astropy.io.fits as pyfits
    import astropy.wcs as pywcs
    import astropy.units as u
    
    from tqdm import tqdm
    import scipy.ndimage as nd
    from grizli import utils

    from grizli.aws import db

    header, wcs = utils.make_wcsheader(
        ra, dec,
        size=size_arcmin * 60,
        pixscale=pixel_scale,
        get_hdu=False
    )
    
    wsr = utils.SRegion(wcs.calc_footprint())

    exp = db.SQL(f"""SELECT *
    FROM roman_assoc
    WHERE filter like '{filter}'
    AND polygon(footprint) && polygon('{wsr.polystr()[0]}')
    """)
        
    NX = header['NAXIS1']
    NY = header['NAXIS2']
    yp, xp = np.indices((NY//sample_factor, NX//sample_factor))*sample_factor
    sh = xp.shape

    msg = f'matched_exptime_map: sample_factor={sample_factor}\n'
    msg += f'matched_exptime_map: ({NY},{NX}) > ({sh[0]}, {sh[1]})\n'
    msg += f'matched_exptime_map: {len(exp)} exposures in {filter}'
    
    utils.log_comment(utils.LOGFILE, msg, verbose=verbose)

    rr, dd = wcs.all_pix2world(xp.flatten(), yp.flatten(), 0)
    coo = np.array([rr, dd]).T

    expm = np.zeros(coo.shape[0], dtype=np.uint32)
    
    added = []
    added_files = None

    for footprint, exptime, ds in tqdm(zip(exp['footprint'], exp['exposure_time'], 
                                                exp['assoc'])):

        added.append(ds)
        
        sr = utils.SRegion(footprint)
        in_fp = sr.path[0].contains_points(coo) #.reshape(sh)

            
        expm[in_fp] += np.uint32(exptime) # *in_fp
        
    ### Put back in original scale
    full_expm = expm.reshape(sh)
    
    header['CRPIX1'] /= sample_factor
    header['CRPIX2'] /= sample_factor
    for i in [1,2]:
        for j in [1,2]:
            k = f'CD{i}_{j}'
            if k in header:
                header[k] *= sample_factor

    header['BUNIT'] = 'second'
    header['SAMPLE'] = sample_factor, 'Sampling factor'
    header["FILTER"] = filter

    hdu = pyfits.ImageHDU(header=header, data=full_expm)

    return hdu



def merge_hips_moc(local="/GrizliImaging2/roman_f106", remote="/s3mnt/dja-hips/hips-gen-roman-f106"):
    """
    Merge MOCs before syncing, e.g., if ``local`` directory only contains
    new tiles and ``remote`` contains others
    """
    import time
    from mocpy import MOC
    from grizli import utils
    import astropy.units as u
    import shutil

    SKY_AREA = 4 * np.pi * u.sr

    local_file = os.path.join(local, "Moc.fits")
    remote_file = os.path.join(remote, "Moc.fits")

    if not os.path.exists(local_file):
        print(f"Local file not found: {local_file}")
        return False
    if not os.path.exists(remote_file):
        print(f"Remote file not found: {remote_file}")
        return False

    local_hpx_file = os.path.join(local, "HpxFinder/Moc.fits")
    remote_hpx_file = os.path.join(remote, "HpxFinder/Moc.fits")

    local_moc = MOC.from_fits(local_file)
    
    if os.path.exists(local_hpx_file):
        local_hpx_moc = MOC.from_fits(local_hpx_file)
    else:
        local_hpx_moc = None

    remote_moc = MOC.from_fits(remote_file)
    if os.path.exists(local_hpx_file):
        remote_hpx_moc = MOC.from_fits(remote_hpx_file)
    else:
        remote_hpx_moc = None

    merged_moc = local_moc.union(remote_moc)
    if (local_hpx_moc is None) | (remote_hpx_moc is None):
        merged_hpx_moc = None
    else:
        merged_hpx_moc = local_hpx_moc.union(remote_hpx_moc)

    # Backup remote to local
    timestamp = utils.nowtime().mjd

    remote_backup = os.path.join(local, f"Moc_{timestamp:.3f}.fits")

    print(f"\nMake backup {remote_file} -> {remote_backup}")

    remote_moc.save(remote_backup, overwrite=True)

    merged_moc.save(local_file, overwrite=True)

    print(f"""
Merge {(local_moc.sky_fraction * SKY_AREA).to(u.deg**2):.2f} {local_file}
    + {(remote_moc.sky_fraction * SKY_AREA).to(u.deg**2):.2f} {remote_file}
    = {(merged_moc.sky_fraction * SKY_AREA).to(u.deg**2):.2f}"""
    )
    
    if merged_hpx_moc is not None:
        print(f""")
  Hpx {(local_hpx_moc.sky_fraction * SKY_AREA).to(u.deg**2):.2f} {local_file}
    + {(remote_hpx_moc.sky_fraction * SKY_AREA).to(u.deg**2):.2f} {remote_file}
    = {(merged_hpx_moc.sky_fraction * SKY_AREA).to(u.deg**2):.2f}
        """)

        remote_hpx_moc.save(
            os.path.join(local, f"HpxFinder/Moc_{timestamp:.3f}.fits"),
            overwrite=True
        )

        merged_hpx_moc.save(local_hpx_file, overwrite=True)

    local_properties_file = os.path.join(local, "properties")
    properties_backup = local_properties_file + f"_{timestamp:.3f}"
    print(f"\ncp {local_properties_file} {properties_backup}\n")
    shutil.copy(local_properties_file, properties_backup)

    with open(local_properties_file) as fp:
        lines = fp.readlines()

    istop = None
    for i, line in enumerate(lines):
        if "moc_sky_fraction" in line:
            istop = i
            break

    if istop is not None:
        lines[i] = f'moc_sky_fraction     = {merged_moc.sky_fraction:.3E}\n'
        with open(local_properties_file, "w") as fp:
            fp.writelines(lines)

    return merged_moc


def linear_wcsmodel_to_fits(wcs):
    """
    Generate a FITS header from a linear `gwcs` WCS object
    """
    from grizli import utils

    wcsh, ww = utils.make_wcsheader()
    tform = wcs._pipeline[0].transform
    wcsh['NAXIS1'], wcsh['NAXIS2'] = wcs.pixel_shape
    wcsh['CRPIX1'], wcsh['CRPIX2'] = tform.crpix + 1
    wcsh['CRVAL1'], wcsh['CRVAL2'] = tform.crval
    wcsh['CDELT1'], wcsh['CDELT2'] = tform.cdelt
    for i in [1,2]:
        for j in [1,2]:
            wcsh.pop(f'CD{i}_{j}')
            wcsh[f'PC{i}_{j}'] = tform.pc[i-1,j-1]

    wcsh['LATPOLE'] = wcsh['CRVAL2']
    
    return wcsh


def merge_level3_coadd(key='057m50x42y53_f158', sync=True, clean=True, calculate_background=True, sep_threshold=3, sep_npix=512, sep_nf=3, **kwargs):
    """
    Merge Level3 files
    """
    import glob
    import numpy as np
    import time

    import astropy.io.fits as pyfits
    import roman_datamodels
    import sep

    from grizli.aws import db
    from msaexp.cloud.utils import download_from_s3, upload_to_s3

    if len(key) == 3:
        key_tile, key_xy, key_filter = key
    elif len(key) == len('057m50x42y53_f158'):
        key_tile = key[:6]
        key_xy = key[6:12]
        key_filter = key[-4:]
    else:
        msg = "key must be either [tile, xy, filter] or '{tile}{xy}_{filter}'"
        return False

    if sync:
        db.execute(f"update roman_level3 set status = 1, ctime={time.time()} where tile = '{key_tile}' AND xy = '{key_xy}' AND filter = '{key_filter}' AND status not in (12, 70)")

    rows = db.SQL(f"select * from roman_level3 where tile = '{key_tile}' AND xy = '{key_xy}' AND filter = '{key_filter}' AND status not in (12, 70)")

    if hasattr(rows["background"], "mask"):
        rows["background"] = rows["background"].filled(0.0)

    print(f"merge_level3_coadd:   {key}  N={len(rows)}")
    
    level3_template = 'r{program:05d}_p_{visit}_{tile}{xy}_{filter}'

    data = {
        "num": [], "vnum": [], "wht": [],
        "files": [], "background": [], "sep_background": []
    }

    for row in rows:
        file = level3_template.format(**row)
        # print(file)
        data["files"].append(file)
        
        # print("xxx: ", get_roman_path(file, '_coadd.asdf', 'L3', **kwargs))
        
        with roman_datamodels.open(
            get_roman_path(file, '_coadd.asdf', 'L3', **kwargs)
        ) as dm:
            wht = dm.weight * 1

            bkg = row["background"]
            sep_bkg = 0.

            has_sep = False

            if bkg == -99:
                bkg = 0.
                calculate_background = False
                msg = f"merge_level3_coadd: {file}  background={bkg:.3f} forced"
                print(msg)

            elif bkg == -999:
                # sep background
                mask = (wht > 0) & (dm.data != 0)
                median = np.nanmedian(dm.data[mask])

                msg = f"merge_level3_coadd: {file}  background={bkg:.3f}"
                msg += f" (median={median:.2f}, "
                msg += f"sep_threshold = {sep_threshold}, "
                msg += f"sep_npix={sep_npix}, sep_nf={sep_nf})"
                print(msg)

                sep.set_extract_pixstack(5000**2)
                sep.set_sub_object_limit(1024*16)

                sep_result = sep.extract(
                    (dm.data - median).astype(np.float32),
                    sep_threshold,
                    mask=(~mask),
                    err=dm.err.astype(np.float32),
                    clean=True,
                    segmentation_map=True
                )

                seg_mask = sep_result[1] > 0

                back = sep.Background(
                    dm.data.astype(np.float32),
                    mask=(~(mask | seg_mask)),
                    bw=sep_npix,
                    bh=sep_npix,
                    fw=sep_nf,
                    fh=sep_nf,
                )
                sep_bkg = back.back(dm.data.dtype)

                bkg = 0.
                calculate_background = False

                data["sep_background"].append(sep_bkg * wht)

                has_sep = True

            if calculate_background & (bkg == 0.0):
                mask = (wht > 0) & (dm.data != 0)
                bkg = np.nanmedian(dm.data[mask])

                if ~np.isfinite(bkg):
                    bkg = 0.

                if sync:
                    if bkg != 0:
                        msg = "merge_level3_coadd: db set background = {this_bkg:.3f}"
                        msg += " for ({tile}{xy}_{filter} {program}_{visit})"
                        print(msg.format(this_bkg=bkg, **row))

                        db.execute(f"""
                        UPDATE roman_level3
                        SET background = {bkg}
                        WHERE tile = '{key_tile}'
                        AND xy = '{key_xy}'
                        AND filter = '{key_filter}'
                        AND visit = '{row["visit"]}'
                        AND program = '{row["program"]}'
                        """)
                    else:
                        print(f"merge_level3_coadd: {file}  background={bkg:.3f} (NaN) !")

            data["num"].append((dm.data - bkg - sep_bkg) * wht)
            data["vnum"].append(dm.err**2 * wht**2)
            data["wht"].append(wht)
            data["background"].append(bkg)

        wcsh = linear_wcsmodel_to_fits(dm.meta.wcs)

    num = np.nansum(data["num"], axis=0)
    vnum = np.nansum(data["vnum"], axis=0)
    wht = np.nansum(data["wht"], axis=0)

    sci = num / wht
    var = vnum / wht**2

    wcsh['NFILES'] = len(data['files'])
    for j, file in enumerate(data['files']):
        wcsh[f'FILE{j:04d}'] = data['files'][j]

    for j, file in enumerate(data['background']):
        wcsh[f'BKG{j:04d}'] = data['background'][j]

    if len(data["sep_background"]) > 0:
        wcsh["SEP_BKG"] = True
        wcsh["SEP_NPIX"] = sep_npix
        wcsh["SEP_NF"] = sep_nf
        wcsh["SEPTHRSH"] = sep_threshold
    else:
        wcsh["SEP_BKG"] = False
        
    img = pyfits.PrimaryHDU(data=sci, header=wcsh)
    prefix = "roman_wfi_{tile}{xy}_{filter}".format(**rows[0])

    print(f"merge_level3_coadd: write output prefix={prefix}")

    img.writeto(prefix + '_drz_sci.fits', overwrite=True, output_verify='fix')
    img.data = wht
    img.writeto(prefix + '_drz_wht.fits', overwrite=True, output_verify='fix')
    img.data = var
    img.writeto(prefix + '_drz_var.fits', overwrite=True, output_verify='fix')

    if len(data["sep_background"]) > 0:
        bkg_sci = np.nansum(data["sep_background"], axis=0) / wht
        img.data = bkg_sci
        img.writeto(
            prefix + '_drz_bkg.fits',
            overwrite=True,
            output_verify='fix'
        )
        
    files = sorted(glob.glob(f"{prefix}*fits"))

    object_path = f"roman/L3/{key_tile}"

    for file in files:
        print(f"merge_level3_coadd: send {file} to s3://dja-hips/{object_path}")
        upload_to_s3(
            file,
            "dja-hips",
            object_path=object_path,
            ExtraArgs={"ACL": "public-read"}
        )
        if clean:
            print(f"rm {file}")
            os.remove(file)

    if sync:
        db.execute(f"update roman_level3 set status = 2, ctime={time.time()} where tile = '{key_tile}' AND xy = '{key_xy}' AND filter = '{key_filter}' AND status not in (12, 70)")

    return key, prefix


def run_one_level3(key=None, sync=True, clean=True, subtract_median=True, **kwargs):
    
    import time
    import sys

    from grizli.aws import db

    # key = None
    for arg in sys.argv:
        if arg.startswith("--key"):
            key = arg.split("=")[1]

    if "--nosync" in sys.argv:
        sync = False

    if "--noclean" in sys.argv:
        clean = False

    use_http_product = "--http" in sys.argv
        
    if key is None:
        rows = db.SQL("select (tile || xy || '_' || filter) as key FROM roman_level3 WHERE status in (0, 4) GROUP BY tile, xy, filter ORDER BY RANDOM() LIMIT 1")
    
        if len(rows) == 0:
            print("nothing to do")
            return False

        key = rows['key'][0]

    lockfile = f"roman-{key}.lock"
    if os.path.exists(lockfile):
        print(f"Found {lockfile}.")
        return False

    with open(lockfile, "w") as fp:
        fp.write(time.ctime() + "\n")

    print(f"==================\n\n{time.ctime()}: Start {key}\n\n==================")

    result = merge_level3_coadd(key=key, sync=sync, clean=clean, subtract_median=subtract_median, use_http_product=use_http_product, **kwargs)

    os.remove(lockfile)

    return True


# def get_trace(ra, dec, wavelengths=None, cal_file=None, dm=None, order="1", **kwargs):
#     """
#     Get trace
#     """
#     from roman_disperser import paths
#     from roman_disperser.optical_model import RomanOpticalModel
#     import roman_disperser.optical_model_jax as omj
#
#     import roman_datamodels as rdm
#
#     if wavelengths is None:
#         wavelengths = np.linspace(1, 1.9, 128)
#
#     if dm is None:
#         opened = True
#         dm = rdm.open(cal_file)
#     else:
#         opened = False
#
#     model = RomanOpticalModel(str(paths.optical_model_path()))
#
#     sca_number = int(dm.meta.instrument["detector"][-2:])
#
#     # Create payload for SCA 1, order +1
#     payload = omj.make_sca_payload(model, sca=sca_number, order=order)
#
#     sca_x, sca_y = dm.meta.wcs.backward_transform(ra, dec)
#
#     trace_x, trace_y = omj.trace_sca(payload, sca_x, sca_y, wavelengths)
#
#     return trace_x, trace_y

# rsky = RomanSkycells()
#
# sr = utils.SRegion(nexus['footprint'][0])
# footprint = sr.xy[0]
#
# result = rsky(footprint, plot=True)


if __name__ == "__main__":
    import sys

    bash_script = """

cd /GrizliImaging/

pyroman

for i in `seq 75`; do python grizli_roman.py; done

# Merge Moc
python /home/ec2-user/grizli_roman.py --merge-moc /GrizliImaging2/roman_f106 /s3mnt/dja-hips/hips-gen-roman-f106

# Level3
cd /GrizliImaging/

pyroman

for i in `seq 8`; do python grizli_roman.py --level3 --http; done

    """

    for i, arg in enumerate(sys.argv):
        if arg.startswith("--merge-moc"):
            local = sys.argv[i+1]
            remote = sys.argv[i+2]
            merge_hips_moc(local, remote)
            sys.exit()

        elif arg.startswith("--level3"):
            run_one_level3()
            sys.exit()

    run_one_assoc()
