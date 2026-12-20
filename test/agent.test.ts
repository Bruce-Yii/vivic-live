import { test } from 'node:test';
import assert from 'node:assert/strict';
import { csvSummary } from '../src/sandbox/agent.ts';

test('CSV sums accept currency symbols and count rows with unparseable nonblank values', () => {
  const csv = [
    '组,金额,运费',
    '甲,"  ￥1,200.50  ",￥20',
    '甲,¥2，000,$10',
    '甲,待核实,未提供',
    '甲,￥ $ %,5',
    ...Array(10).fill('乙,10%,'),
    '乙,Infinity,',
    '乙,   ,',
    '乙',
    '丙,10%,',
  ].join('\n');
  const { columns, groups } = csvSummary(csv, '组', ['金额', '运费']);
  const amount = columns.find(c => c.name === '金额');
  assert.equal(amount?.type, 'number');
  assert.equal(amount?.count, 13);
  assert.equal(amount?.sum, 3310.5);
  assert.equal(amount?.min, 10);
  assert.equal(amount?.unparsed, 3);
  assert.deepEqual(groups, [
    { 组: '甲', count: 4, 金额: 3200.5, 运费: 35, unparsed: 2 },
    { 组: '乙', count: 13, 金额: 100, 运费: 0, unparsed: 1 },
    { 组: '丙', count: 1, 金额: 10, 运费: 0 },
  ]);
});

test('CSV groups keep a source field named unparsed and report affected cells separately', () => {
  const csv = 'unparsed,金额,运费\n42,12,3\n42,?,?';
  assert.deepEqual(csvSummary(csv, 'unparsed', ['金额', '运费']).groups,
    [{ unparsed: '42', count: 2, 金额: 12, 运费: 3, unparsedCells: 2 }]);
  assert.deepEqual(csvSummary(csv, '运费', ['unparsed', '金额']).groups, [
    { 运费: '3', count: 1, unparsed: 42, 金额: 12 },
    { 运费: '?', count: 1, unparsed: 42, 金额: 0, unparsedCells: 1 },
  ]);
});

test('accounting amounts and the exact 80 percent boundary work for columns and groups', () => {
  const csv = ['组,金额', '甲,(¥200.00)', '甲,"（￥1,200.50）"', '甲,¥(200.00)', '甲,(0)', '甲,待核实'].join('\n');
  const { columns } = csvSummary(csv);
  assert.deepEqual(columns[1], {
    name: '金额', type: 'number', count: 4, sum: -1600.5, min: -1200.5, max: 0, mean: -400.125, unparsed: 1,
  });
  assert.deepEqual(csvSummary(csv, '组', ['金额']).groups, [{ 组: '甲', count: 5, 金额: -1600.5, unparsed: 1 }]);
});

test('explicit sum columns report invalid signs and handle zero valid values', () => {
  const csv = ['组,金额,待定,空列', '甲,(5),无,', '甲,-(200),?,', '甲,(-200),,', '甲,（+￥200）,,',
    '甲,(￥),,', '甲,(200）,,', '甲,((200)),,'].join('\n');
  const { columns, groups } = csvSummary(csv, '组', ['金额', '待定', '空列']);
  assert.deepEqual(columns.slice(1), [
    { name: '金额', type: 'number', count: 1, sum: -5, min: -5, max: -5, mean: -5, unparsed: 6 },
    { name: '待定', type: 'number', count: 0, sum: 0, min: null, max: null, mean: null, unparsed: 2 },
    { name: '空列', type: 'number', count: 0, sum: 0, min: null, max: null, mean: null, unparsed: 0 },
  ]);
  assert.deepEqual(groups, [{ 组: '甲', count: 7, 金额: -5, 待定: 0, 空列: 0, unparsed: 7 }]);
});
