import React, { useId } from 'react';
import { TensorGrid } from './TensorGrid';
import { sideRowStart } from './steps';
import styles from './styles.module.scss';

type ReshardSide = {
  label: string;
  activeRows: number;
  caption: string;
  description: string;
  cellValue?: string;
};

type ReshardScenario = {
  tensorName: string;
  rows: number;
  columns: number;
  collective: string;
  showCoordinates?: boolean;
  from: ReshardSide;
  to: ReshardSide;
};

const SHARDED_TO_REPLICATED: ReshardScenario = {
  tensorName: 'x',
  rows: 8,
  columns: 4,
  collective: 'allgather()',
  showCoordinates: true,
  from: {
    label: 'Sharded(0)',
    activeRows: 4,
    caption: 'x: Sharded(0)',
    description: 'Each device holds one 4-row shard of x.',
  },
  to: {
    label: 'Replicated()',
    activeRows: 8,
    caption: 'y = transfer_to(x, DeviceMapping(mesh, (Replicated(),)))',
    description:
      'transfer_to() returns y with all 8 rows on each device. x remains Sharded(0).',
  },
};

export function ReshardingViz({
  scenario = SHARDED_TO_REPLICATED,
}: {
  scenario?: ReshardScenario;
}) {
  const captionId = useId();

  const renderSide = (side: ReshardSide) => (
    <div className={styles.side}>
      <p className={styles.sideHeading}>{side.label}</p>
      <div className={styles.devices}>
        {[0, 1].map((device) => (
          <div className={styles.device} key={device}>
            <div className={styles.panelHeading}>
              <code>[{device}]</code>
              <span className={styles.shape}>
                ({side.activeRows}, {scenario.columns})
              </span>
            </div>
            <TensorGrid
              rows={scenario.rows}
              columns={scenario.columns}
              activeRowStart={sideRowStart(
                side.activeRows,
                device,
                scenario.rows
              )}
              activeRowCount={side.activeRows}
              showCoordinates={scenario.showCoordinates}
              cellValue={side.cellValue}
              label={`${scenario.tensorName}.local_shards[${device}]`}
            />
          </div>
        ))}
      </div>
    </div>
  );

  return (
    <figure className={styles.root} aria-describedby={captionId}>
      <div className={styles.reshardScene}>
        <p className={styles.sceneHeading}>
          <code>{scenario.tensorName}.local_shards</code>
        </p>
        <div className={styles.twoSides}>
          {renderSide(scenario.from)}
          <div className={styles.sideCue} aria-hidden="true">
            <span>{scenario.collective}</span>
            <span className={styles.sideCueArrow}>→</span>
          </div>
          {renderSide(scenario.to)}
        </div>
      </div>
      <figcaption className={styles.mapping} id={captionId}>
        <span className={styles.srOnly}>
          {scenario.from.description} {scenario.to.description}
        </span>
        <code>{scenario.to.caption}</code>
      </figcaption>
    </figure>
  );
}

export function PartialSumViz({
  rows = 4,
  columns = 4,
  partialValue,
  totalValue,
}: {
  rows?: number;
  columns?: number;
  partialValue: string;
  totalValue: string;
}) {
  const scenario: ReshardScenario = {
    tensorName: 'y',
    rows,
    columns,
    collective: 'allreduce()',
    showCoordinates: false,
    from: {
      label: 'Partial()',
      activeRows: rows,
      caption: 'y: Partial()',
      description: `Each device holds one term of the sum: ${partialValue} in every element.`,
      cellValue: partialValue,
    },
    to: {
      label: 'Replicated()',
      activeRows: rows,
      caption: 'y.to(DeviceMapping(mesh, (Replicated(),)))',
      description: `The allreduce adds the terms, so every device holds ${totalValue} in every element.`,
      cellValue: totalValue,
    },
  };

  return <ReshardingViz scenario={scenario} />;
}
