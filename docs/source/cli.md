# Command line

`gmrtbeam` installs a command-line tool with four commands. Run `gmrtbeam <command> --help` for
all the options.

```bash
# Compute a beam, print its parameters, and write it to FITS.
gmrtbeam beam -f 650 -r 12h00m00s -d 30d00m00s -D 01/01/25 -T 12:00:00 --fits beam.fits

# Fit it at several levels (with a TGC antenna mask).
gmrtbeam fit -f 650 -r 12h -d 30d -D 01/01/25 -T 12:00:00 -m 17334271 --levels 0.4 0.5 0.6

# Tile 160 beams and write the run, DS9 regions and a SPOTLIGHT beam file.
gmrtbeam tile -f 650 -r 12h -d 30d -t 1735713000 -n 160 -o run.json --ds9 tiling.reg --crtf tiling.crtf \
    --spotlight ra-dec_centers.txt

# Unsupervised tiling for a scan, from TGC's inputs (as refs/at/auto_tile.py).
gmrtbeam auto -a 69287935 -r 4.916352 -d -0.168204 -f 400 -t 1732980548 -s 600 -n 160 \
    -c frb_psr_rat_mag_list.csv -o outdir/
```
