// Minimal assertions: print PASS/FAIL and make the process exit non-zero if anything failed.
export function expect(cond, msg) {
  console.log((cond ? 'PASS ' : 'FAIL ') + msg);
  if (!cond) process.exitCode = 1;
}
