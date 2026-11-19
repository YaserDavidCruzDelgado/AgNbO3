#!/bin/bash
set -e for ecut in 15 20 25 30 35 40 do echo "Running AgNbO3 with ecut = ${ecut} Ha" 
    mkdir -p ecut_${ecut} sed "s/ecut 20.0/ecut ${ecut}/" 
        ag_scfcv.abi > ecut_${ecut}/ag_scfcv.abi
    ( cd ecut_${ecut} abinit ag_scfcv.abi >& ag_scfcv.log ) done echo "All calculations completed."
