import React from 'react';
import { TensorGrid } from './TensorGrid';
import { sideRowStart } from './steps';
import styles from './styles.module.scss';

type ReshardSide = {
  tensorName: string;
  label: string;
  activeRows: number;
  description: string;
  cellValue?: string;
};

type ReshardScenario = {
  rows: number;
  columns: number;
  collective: string;
  mapping: string;
  showCoordinates?: boolean;
  from: ReshardSide;
  to: ReshardSide;
};

const SHARDED_TO_REPLICATED: ReshardScenario = {
  rows: 8,
  columns: 4,
  collective: 'allgather()',
  mapping: 'y = transfer_to(x, DeviceMapping(mesh, (Replicated(),)))',
  showCoordinates: true,
  from: {
    tensorName: 'x',
    label: 'Sharded(0)',
    activeRows: 4,
    description: 'Each device holds one 4-row shard of x.',
  },
  to: {
    tensorName: 'y',
    label: 'Replicated()',
    activeRows: 8,
    description:
      'transfer_to() returns y with all 8 rows on each device. x remains Sharded(0).',
  },
};

export function ReshardingViz({
  scenario = SHARDED_TO_REPLICATED,
}: {
  scenario?: ReshardScenario;
}) {
  const renderSide = (side: ReshardSide) => (
    <div className={styles.side}>
      <p className={styles.sideHeading}>{side.tensorName}.local_shards</p>
      <p className={styles.sidePlacement}>{side.label}</p>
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
              label={`${side.tensorName}.local_shards[${device}]`}
            />
          </div>
        ))}
      </div>
    </div>
  );

  return (
    <div className={styles.root}>
      <span className={styles.srOnly}>
        {scenario.from.description} {scenario.to.description}
      </span>
      <div className={styles.reshardScene}>
        <div className={styles.twoSides}>
          {renderSide(scenario.from)}
          <div className={styles.sideCue} aria-hidden="true">
            <span>{scenario.collective}</span>
            <svg
              className={styles.sideCueArrow}
              viewBox="0 0 18 12"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.25"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M1 6 H16.5 M11.5 1.5 L16.5 6 L11.5 10.5" />
            </svg>
          </div>
          {renderSide(scenario.to)}
        </div>
      </div>
      <div className={styles.mapping}>
        <code>{scenario.mapping}</code>
      </div>
    </div>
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
    rows,
    columns,
    collective: 'allreduce()',
    mapping: 'y.to(DeviceMapping(mesh, (Replicated(),)))',
    showCoordinates: false,
    from: {
      tensorName: 'y',
      label: 'Partial()',
      activeRows: rows,
      description: `Each device holds one term of the sum: ${partialValue} in every element.`,
      cellValue: partialValue,
    },
    to: {
      tensorName: 'y',
      label: 'Replicated()',
      activeRows: rows,
      description: `The allreduce adds the terms, so every device holds ${totalValue} in every element.`,
      cellValue: totalValue,
    },
  };

  return <ReshardingViz scenario={scenario} />;
}
