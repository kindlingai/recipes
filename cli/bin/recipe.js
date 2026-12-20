#!/usr/bin/env node
// npx @kindlingai/recipe <id> [dir]: one model recipe folder from kindlingai/recipes in a folder of its own.
// Needs git. Reads the repo's index.v2.json (or historical index.json with --ref) to find the recipe, then fetches
// only that folder (a shallow, blobless, sparse clone), or with --history the folder's own history re-rooted to it.

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const REPO = "https://github.com/kindlingai/recipes.git";
const SAFE_ID_RE = /^[a-z0-9][a-z0-9._-]*$/i;
const USAGE = `Usage: npx @kindlingai/recipe <id> [dir] [options]
       npx @kindlingai/recipe --list

Writes [dir] (default ./<id>) with that model's v2 recipe folder (model.json and overlays.json)
resolved from index.v2.json in kindlingai/recipes. For historical v1 commits containing index.json,
pass --ref <commit>.

Options:
  --list          list every available model: id, workload, variants, title
  --history       make <dir> a git repo holding the recipe's own history, the folder as its root
  --ref <ref>     a branch, tag or commit of kindlingai/recipes (default: its default branch)
  --repo <url>    another clone or fork of kindlingai/recipes (a URL or a local path)
  -h, --help      this help
  -v, --version   the CLI's version`;

class Fail extends Error {}

function assertSafeId(id, source = "model id") {
  if (
    typeof id !== "string" ||
    !id ||
    id === "." ||
    id === ".." ||
    id.includes("..") ||
    id.includes("/") ||
    id.includes("\\") ||
    id.includes("\0") ||
    !SAFE_ID_RE.test(id)
  ) {
    throw new Fail(`invalid ${source} ${JSON.stringify(id)}`);
  }
}

function assertSafeRelPath(relPath, source = "recipe path") {
  if (
    typeof relPath !== "string" ||
    !relPath ||
    relPath.startsWith("/") ||
    relPath.includes("\\") ||
    relPath.includes("\0")
  ) {
    throw new Fail(`invalid ${source} ${JSON.stringify(relPath)}`);
  }
  const parts = relPath.split("/");
  if (
    parts.some(
      (p) => !p || p === "." || p === ".." || p.includes("..") || p.toLowerCase() === ".git" || !SAFE_ID_RE.test(p),
    )
  ) {
    throw new Fail(`invalid ${source} ${JSON.stringify(relPath)}`);
  }
}

function validateWant(want) {
  if (typeof want !== "string") throw new Fail("invalid model id");
  const key = want.replace(/\/+$/, "");
  assertSafeRelPath(key, "model id");
  return key;
}

function parseArgs(argv) {
  const opts = { positional: [], list: false, history: false, ref: null, repo: REPO };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const value = () => {
      const v = a.includes("=") ? a.slice(a.indexOf("=") + 1) : argv[++i];
      if (!v) throw new Fail(`${a.split("=")[0]} needs a value`);
      return v;
    };
    if (a === "-h" || a === "--help") opts.help = true;
    else if (a === "-v" || a === "--version") opts.version = true;
    else if (a === "--list") opts.list = true;
    else if (a === "--history") opts.history = true;
    else if (a === "--ref" || a.startsWith("--ref=")) opts.ref = value();
    else if (a === "--repo" || a.startsWith("--repo=")) opts.repo = value();
    else if (a.startsWith("-")) throw new Fail(`unknown option ${a}`);
    else opts.positional.push(a);
  }
  if (opts.ref && opts.ref.startsWith("-")) throw new Fail(`invalid --ref ${JSON.stringify(opts.ref)}`);
  if (opts.repo && opts.repo.startsWith("-")) throw new Fail(`invalid --repo ${JSON.stringify(opts.repo)}`);
  // A local path works as a repo; git needs a file:// URL for --filter and --depth to apply.
  if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(opts.repo) && !/^[^/]+@[^/]+:/.test(opts.repo) && fs.existsSync(opts.repo)) {
    opts.repo = pathToFileURL(path.resolve(opts.repo)).href;
  }
  return opts;
}

function git(args, { cwd, env, input } = {}) {
  const r = spawnSync("git", args, { cwd, input, encoding: "utf8", env: { ...process.env, ...env }, maxBuffer: 1 << 28 });
  if (r.error?.code === "ENOENT") throw new Fail("git is not installed: https://git-scm.com/downloads");
  if (r.error) throw r.error;
  if (r.status !== 0) throw new Fail(`git ${args.join(" ")} failed:\n${(r.stderr || r.stdout).trim()}`);
  return r.stdout;
}

function say(msg) {
  process.stderr.write(`${msg}\n`);
}

// A shallow, blobless clone with nothing checked out: commits and trees of one revision, files fetched on demand.
function shallowClone(repo, ref, dir) {
  git(["clone", "--quiet", "--depth", "1", "--filter=blob:none", "--no-checkout", "--", repo, dir]);
  if (!ref) return "HEAD";
  git(["fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", ref], { cwd: dir });
  return git(["rev-parse", "FETCH_HEAD"], { cwd: dir }).trim();
}

function parseJson(text, filename) {
  try {
    return JSON.parse(text);
  } catch (err) {
    throw new Fail(`${filename} is not valid JSON: ${err.message}`);
  }
}

function readIndexes(dir, rev) {
  let v2 = null;
  let v2Text = null;
  try {
    v2Text = git(["show", `${rev}:index.v2.json`], { cwd: dir });
  } catch {}
  if (v2Text !== null) {
    const index = parseJson(v2Text, "index.v2.json");
    if (
      typeof index?.schema !== "string" ||
      !index.schema.startsWith("2.") ||
      !index.models ||
      typeof index.models !== "object" ||
      Array.isArray(index.models)
    ) {
      throw new Fail(`index.v2.json schema ${JSON.stringify(index?.schema)} is not supported: update the CLI`);
    }
    v2 = index;
  }

  let v1 = null;
  let v1Text = null;
  try {
    v1Text = git(["show", `${rev}:index.json`], { cwd: dir });
  } catch {}
  if (v1Text !== null) {
    const index = parseJson(v1Text, "index.json");
    if (index?.version !== 1 || !Array.isArray(index.recipes)) {
      throw new Fail(`index.json version ${JSON.stringify(index?.version)} is not supported: update the CLI`);
    }
    v1 = index;
  }

  if (!v2 && !v1) {
    throw new Fail("this revision of the recipes repo has neither index.v2.json nor index.json");
  }
  return { v2, v1 };
}

function activeV2Variants(doc) {
  return (Array.isArray(doc?.variants) ? doc.variants : []).filter((v) => v && typeof v === "object" && v.status !== "retired");
}

function v2Status(active) {
  if (active.length === 0) return "retired";
  if (active.every((v) => v.status === "experimental")) return "experimental";
  return "stable";
}

function findV2(index, want) {
  const key = validateWant(want);
  assertSafeId(key, "model id");
  if (Object.hasOwn(index.models, key)) {
    const doc = index.models[key];
    if (!doc || typeof doc !== "object") throw new Fail(`invalid model entry for ${key} in index.v2.json`);
    const meta = doc.model && typeof doc.model === "object" ? doc.model : {};
    if (meta.id !== undefined && meta.id !== key) {
      throw new Fail(`index.v2.json model.id ${JSON.stringify(meta.id)} does not match key ${JSON.stringify(key)}`);
    }
    const active = activeV2Variants(doc);
    const repoSlug = typeof index.repo === "string" && index.repo ? index.repo : "kindlingai/recipes";
    return {
      version: 2,
      id: key,
      path: key,
      title: meta.title || key,
      workload: meta.workload || "-",
      variants: active.map((v) => v.name).filter((n) => typeof n === "string" && n),
      status: v2Status(active),
      url: `https://github.com/${repoSlug}/tree/main/${key}`,
    };
  }
  const q = key.toLowerCase();
  const near = Object.keys(index.models)
    .sort()
    .filter((id) => id.toLowerCase().includes(q) || q.includes(id.toLowerCase()));
  throw new Fail(
    `no recipe ${want}` +
      (near.length ? `. Close:\n${near.map((id) => `  ${id}`).join("\n")}` : "") +
      "\nnpx @kindlingai/recipe --list shows them all",
  );
}

function findV1Match(index, key) {
  const hit = index.recipes.find((r) => r.id === key || r.path === key);
  if (!hit) return null;
  assertSafeId(hit.id, "index recipe id");
  if (hit.status !== "external") assertSafeRelPath(hit.path, "index recipe path");
  return { version: 1, ...hit };
}

function findV1(index, want) {
  const key = validateWant(want);
  const hit = findV1Match(index, key);
  if (hit) return hit;
  const q = key.toLowerCase();
  const near = index.recipes.filter((r) => r.id.includes(q) || r.path.includes(q) || q.includes(r.model));
  throw new Fail(
    `no recipe ${want}` +
      (near.length ? `. Close:\n${near.map((r) => `  ${r.id}`).join("\n")}` : "") +
      "\nnpx @kindlingai/recipe --list shows them all",
  );
}

function findRecipe(indexes, want) {
  const { v2, v1 } = indexes;
  const key = validateWant(want);
  if (v2 && SAFE_ID_RE.test(key) && Object.hasOwn(v2.models, key)) {
    return findV2(v2, want);
  }
  if (v1) {
    const v1Hit = findV1Match(v1, key);
    if (v1Hit) return v1Hit;
  }
  return v2 ? findV2(v2, want) : findV1(v1, want);
}

function listV2(index) {
  const rows = Object.keys(index.models)
    .sort()
    .flatMap((id) => {
      const doc = index.models[id];
      if (!doc || typeof doc !== "object") return [];
      const meta = doc.model && typeof doc.model === "object" ? doc.model : {};
      if (meta.available === false) return [];
      const active = activeV2Variants(doc);
      if (active.length === 0) return [];
      const variants = active
        .map((v) => v.name)
        .filter((n) => typeof n === "string" && n)
        .join(",");
      return [[id, meta.workload || "-", variants || "-", meta.title || id]];
    });
  const w = [0, 1, 2].map((i) => Math.max(0, ...rows.map((row) => row[i].length)));
  for (const row of rows) process.stdout.write(`${row.map((c, i) => (i < 3 ? c.padEnd(w[i]) : c)).join("  ")}\n`);
}

function listV1(index) {
  const rows = index.recipes
    .filter((r) => r.status !== "retired")
    .map((r) => [r.id, `${r.count}x ${r.hardware_name}`, r.status, r.path]);
  const w = [0, 1, 2].map((i) => Math.max(0, ...rows.map((row) => row[i].length)));
  for (const row of rows) process.stdout.write(`${row.map((c, i) => (i < 3 ? c.padEnd(w[i]) : c)).join("  ")}\n`);
}

function emptyTarget(dest) {
  let st;
  try {
    st = fs.lstatSync(dest);
  } catch (err) {
    if (err?.code === "ENOENT") return;
    throw err;
  }
  if (!st.isDirectory()) throw new Fail(`${dest} exists and is not a directory`);
  if (fs.readdirSync(dest).length) throw new Fail(`${dest} exists and is not empty`);
}

// The recipe folder alone, no git: sparse-checkout one folder of the shallow clone and move it out.
function fetchFolder(tmp, rev, recipe, dest) {
  assertSafeRelPath(recipe.path, "recipe path");
  git(["sparse-checkout", "set", "--no-cone", `/${recipe.path}/`], { cwd: tmp });
  git(["checkout", "--quiet", rev], { cwd: tmp });
  const root = path.resolve(tmp);
  const src = path.resolve(root, recipe.path);
  let srcSt;
  try {
    srcSt = fs.lstatSync(src);
  } catch (err) {
    if (err?.code === "ENOENT") throw new Fail(`recipe folder ${recipe.path} not found in revision ${rev}`);
    throw err;
  }
  if (!src.startsWith(`${root}${path.sep}`) || !srcSt.isDirectory()) {
    throw new Fail(`recipe folder ${recipe.path} not found in revision ${rev}`);
  }
  const realRoot = fs.realpathSync(root);
  const realSrc = fs.realpathSync(src);
  if (!realSrc.startsWith(`${realRoot}${path.sep}`)) {
    throw new Fail(`recipe folder ${recipe.path} escapes repository root`);
  }
  try {
    const dstSt = fs.lstatSync(dest);
    if (!dstSt.isDirectory()) throw new Fail(`${dest} exists and is not a directory`);
    fs.rmdirSync(dest);
  } catch (err) {
    if (err instanceof Fail) throw err;
    if (err?.code === "ENOTEMPTY" || err?.code === "EEXIST") {
      throw new Fail(`${dest} exists and is not empty`);
    }
    if (err?.code !== "ENOENT") throw err;
  }
  fs.renameSync(src, dest);
}

// A git repo of the recipe's own history with the folder as its root. git filter-branch --subdirectory-filter keeps
// the commits that touch the folder. A recipe adopted from its own repo (tools/adopt.sh) starts at a commit "Move
// <repo> into <path>/" whose parent is that repo's head, files at the root: the filtered history is grafted onto it,
// so the repo's earlier commits come along.
function fetchHistory(repo, ref, recipe, tmp, dest) {
  assertSafeRelPath(recipe.path, "recipe path");
  // bare: filter-branch refuses a clone whose (empty) index differs from HEAD, and needs no work tree
  git(["clone", "--quiet", "--bare", "--", repo, tmp]);
  let rev = "HEAD";
  if (ref) {
    git(["fetch", "--quiet", "origin", ref], { cwd: tmp });
    rev = "FETCH_HEAD";
  }
  git(["branch", "--quiet", "--force", "recipe", rev], { cwd: tmp });
  const moved = git(["log", "--format=%H %P%x09%s", "recipe", "--", recipe.path], { cwd: tmp })
    .split("\n")
    .map((l) => l.split("\t"))
    .find(([, subject]) => subject && subject.endsWith(` into ${recipe.path}/`) && subject.startsWith("Move "));
  const env = { FILTER_BRANCH_SQUELCH_WARNING: "1" };
  git(["filter-branch", "--subdirectory-filter", recipe.path, "--", "recipe"], { cwd: tmp, env });
  if (moved) {
    const [, parent] = moved[0].split(" ");
    const roots = git(["rev-list", "--max-parents=0", "recipe"], { cwd: tmp }).trim().split("\n");
    if (roots.length === 1 && parent) {
      git(["replace", "--graft", roots[0], parent], { cwd: tmp });
      // bake the graft into the move commit and its descendants only: the old repo's commits keep their ids (and
      // their signatures, which a rewrite would drop)
      git(["filter-branch", "--force", "--", "recipe", `^${parent}`], { cwd: tmp, env });
    }
  }
  // --no-local packs only what the branch reaches, not every recipe's objects
  git(["clone", "--quiet", "--no-local", "--single-branch", "--branch", "recipe", "--", tmp, dest]);
  git(["branch", "--quiet", "-m", "recipe", "main"], { cwd: dest });
  git(["remote", "remove", "origin"], { cwd: dest });
  // the clone brought the tags on this history, which tools/adopt.sh named <id>/<name>: give them their names back
  const prefix = `refs/tags/${recipe.id}/`;
  for (const line of git(["for-each-ref", "--format=%(objectname) %(refname)", prefix], { cwd: dest }).split("\n")) {
    const [sha, tagRef] = line.split(" ");
    if (!tagRef) continue;
    git(["update-ref", `refs/tags/${tagRef.slice(prefix.length)}`, sha], { cwd: dest });
    git(["update-ref", "-d", tagRef], { cwd: dest });
  }
  if (recipe.version === 1) {
    fs.appendFileSync(path.join(dest, ".git", "info", "exclude"), ".env\n");
  }
}

function prepare(dest) {
  const example = path.join(dest, ".env.example");
  const env = path.join(dest, ".env");
  let st;
  try {
    st = fs.lstatSync(example);
  } catch (err) {
    if (err?.code === "ENOENT") return false;
    throw err;
  }
  if (!st.isFile()) return false;
  const realDest = fs.realpathSync(dest);
  const realEx = fs.realpathSync(example);
  if (!realEx.startsWith(`${realDest}${path.sep}`)) return false;
  try {
    fs.copyFileSync(example, env, fs.constants.COPYFILE_EXCL);
    return true;
  } catch (err) {
    if (err?.code === "EEXIST") return false;
    throw err;
  }
}

function main(argv) {
  const opts = parseArgs(argv);
  if (opts.help) return void process.stdout.write(`${USAGE}\n`);
  if (opts.version) {
    const pkg = JSON.parse(fs.readFileSync(new URL("../package.json", import.meta.url), "utf8"));
    return void process.stdout.write(`${pkg.version}\n`);
  }
  if (!opts.list && opts.positional.length === 0) throw new Fail(USAGE);
  if (opts.positional.length > 2) throw new Fail(`too many arguments: ${opts.positional.slice(2).join(" ")}`);

  const want = opts.positional[0];
  const destArg = opts.positional[1];
  if (!opts.list) validateWant(want);
  if (destArg !== undefined && !destArg.trim()) throw new Fail("invalid destination directory");

  const parent = path.resolve(destArg ? path.dirname(destArg) : ".");
  fs.mkdirSync(parent, { recursive: true });
  // the scratch clone sits next to the target so the final move is a rename on one filesystem
  const tmp = fs.mkdtempSync(path.join(opts.list ? fs.realpathSync(process.env.TMPDIR || "/tmp") : parent, ".kindling-recipe-"));
  try {
    say(`Reading the recipe index from ${opts.repo}${opts.ref ? ` at ${opts.ref}` : ""}`);
    const rev = shallowClone(opts.repo, opts.ref, path.join(tmp, "index"));
    const indexes = readIndexes(path.join(tmp, "index"), rev);
    if (opts.list) return indexes.v2 ? listV2(indexes.v2) : listV1(indexes.v1);

    const recipe = findRecipe(indexes, want);
    assertSafeId(recipe.id, "model id");
    const dest = path.resolve(destArg ?? recipe.id);
    emptyTarget(dest);
    if (recipe.status === "retired") say(`${recipe.id} is retired: it is kept for reference and no longer maintained`);

    if (recipe.version === 1 && recipe.status === "external") {
      const src = recipe.kindling.source;
      say(`${recipe.id} lives in its own repo, ${src.repo}: cloning it`);
      const args = ["clone", "--quiet", "--recurse-submodules"];
      if (!opts.history) args.push("--depth", "1", "--shallow-submodules");
      if (src.ref) args.push("--branch", src.ref);
      git([...args, "--", `https://github.com/${src.repo}.git`, dest]);
    } else if (opts.history) {
      say(`Fetching ${recipe.path} with its history`);
      fetchHistory(opts.repo, opts.ref, recipe, path.join(tmp, "history"), dest);
    } else {
      say(`Fetching ${recipe.path}`);
      fetchFolder(path.join(tmp, "index"), rev, recipe, dest);
    }

    const rel = path.relative(process.cwd(), dest) || ".";
    if (recipe.version === 2) {
      const out = [
        "",
        `${recipe.id}: ${recipe.title}`,
        `workload: ${recipe.workload}${recipe.variants.length ? ` (${recipe.variants.join(", ")})` : ""} (${recipe.status})`,
        "",
        `  cd ${rel}`,
        `  tesserax --recipe kindling:${recipe.id} serve   # resolve and run with tesserax`,
        "",
        `Browse it at ${recipe.url}`,
      ];
      process.stdout.write(`${out.join("\n")}\n`);
      return;
    }

    const madeEnv = prepare(dest);
    const out = [
      "",
      `${recipe.id}: ${recipe.kindling.title}${recipe.kindling.variant ? `, ${recipe.kindling.variant}` : ""}`,
      `on ${recipe.count}x ${recipe.hardware_name} (${recipe.status})`,
      "",
      `  cd ${rel}`,
    ];
    if (madeEnv) out.push("  $EDITOR .env               # .env is a copy of .env.example: set it for your boxes");
    // A generated tessera recipe is recipe.toml and kindling.json alone: no README to read, no compose file to start.
    if (fs.existsSync(path.join(dest, "README.md")))
      out.push(`  less README.md             # the quickstart: what you need, then the commands`);
    if (fs.existsSync(path.join(dest, "recipe.toml"))) out.push(`  tesserax --recipe .        # run it with tesserax`);
    out.push("", `Browse it at ${recipe.url}`);
    process.stdout.write(`${out.join("\n")}\n`);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

try {
  main(process.argv.slice(2));
} catch (err) {
  if (!(err instanceof Fail)) throw err;
  say(err.message.startsWith("Usage:") ? err.message : `kindling-recipe: ${err.message}`);
  process.exit(1);
}
