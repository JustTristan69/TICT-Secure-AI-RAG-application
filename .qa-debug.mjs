export default async function run(page, ui) {
  await page.click('#mode-repo');
  await page.click('#provider-github');
  await page.click('#repo-url');
  await page.keyboard.type('https://github.com/pallets/flask', { delay: 10 });
  const out = [];
  out.push({ afterUrl: await page.evaluate(() => ({ d: document.getElementById('analyse-button').disabled, s: document.getElementById('upload-status').textContent })) });
  await page.fill('#repo-branch', 'main');
  out.push({ afterBranch: await page.evaluate(() => ({ d: document.getElementById('analyse-button').disabled, s: document.getElementById('upload-status').textContent })) });
  await page.fill('#repo-token', 'ghp_xxx');
  out.push({ afterToken: await page.evaluate(() => ({ d: document.getElementById('analyse-button').disabled, s: document.getElementById('upload-status').textContent })) });
  // now reload the page and see if a URL can be entered without choosing provider
  await page.reload();
  await page.waitForTimeout(500);
  out.push({
    reloadedMode: await page.evaluate(() => ({
      modeRepoActive: document.getElementById('mode-repo').classList.contains('active'),
      providerSelectHidden: document.getElementById('repo-provider-select').hidden,
      repoSectionHidden: document.getElementById('repo-section').hidden,
      urlEnabled: !document.getElementById('repo-url').disabled,
    }))
  });
  return out;
}
