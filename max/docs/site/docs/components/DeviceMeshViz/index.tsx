import React from 'react';
import { ShardMappingViz } from './ShardMappingViz';
import { TensorGrid } from './TensorGrid';
import styles from './styles.module.scss';

export function LocalShardsViz() {
  return (
    <ShardMappingViz
      rows={8}
      shardRows={[4, 4]}
      initialCell={{ row: 5, column: 2 }}
      placementLabel="Sharded(0)"
    />
  );
}

export function UnevenShardsViz() {
  return (
    <ShardMappingViz
      rows={10}
      shardRows={[3, 3, 2, 2]}
      initialCell={{ row: 8, column: 2 }}
      placementLabel="Sharded(0), Sharded(0)"
    />
  );
}

// x is (8, 4) on a 2 x 2 mesh of (dp, tp) with (Replicated(), Sharded(0)): the
// tp axis halves the rows and the dp axis repeats them on both of its devices.
// A cell is colored by its tp coordinate, so the panels that hold the same rows
// share a color.
const MESH_DEVICES = [
  { index: 0, dp: 0, tp: 0 },
  { index: 1, dp: 0, tp: 1 },
  { index: 2, dp: 1, tp: 0 },
  { index: 3, dp: 1, tp: 1 },
];

export function MeshGridViz() {
  const rows = 8;
  const columns = 4;
  const activeRows = rows / 2;

  return (
    <div className={styles.root}>
      <div className={styles.meshScene}>
        <div className={styles.devices}>
          {MESH_DEVICES.map((device) => (
            <div className={styles.device} key={device.index}>
              <div className={styles.panelHeading}>
                <code>device {device.index}</code>
                <span className={styles.shape}>
                  dp={device.dp} · tp={device.tp} · ({activeRows}, {columns})
                </span>
              </div>
              <TensorGrid
                rows={rows}
                columns={columns}
                device={device.tp}
                activeRowStart={device.tp * activeRows}
                activeRowCount={activeRows}
                colored
                showCoordinates
                label={`x.local_shards[${device.index}]`}
              />
            </div>
          ))}
        </div>
      </div>
      <div className={styles.mapping}>
        <code>
          DeviceMapping(DeviceMesh(dp=2, tp=2), [Replicated(), Sharded(axis=0)])
        </code>
      </div>
    </div>
  );
}

export { PartialSumViz, ReshardingViz } from './ReshardingViz';
