async (page) => {
  const p2 = await page.context().newPage();
  const rd = async (name) => { await p2.goto('file:///D:/program/NOTES/playground/BigQuantGame/scratch/jobs/' + name); return await p2.evaluate(() => document.body.innerText); };
  const cur = JSON.parse(await rd('current.json')).name;
  const cfg = JSON.parse(await rd(cur + '.json'));
  const src = await rd('runner_body.js');
  await p2.close();
  await page.bringToFront();
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  return await new AsyncFunction('page', 'CFG', src)(page, cfg);
}
