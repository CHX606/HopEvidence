"use strict";

const byId = (id) => {
  const node = document.getElementById(id);
  if (!node) throw new Error("页面缺少 " + id);
  return node;
};
const query = /** @type {HTMLInputElement} */ (byId("query"));
const panel = byId("decision");
let revision = 0;

function element(tag, text, className = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function button(text, handler, className = "") {
  const action = element("button", text, className);
  action.addEventListener("click", handler);
  return action;
}

function chain(path, entity, end) {
  const labels = path.traces[end] || [entity];
  const row = element("div", "", "chain");
  path.roles.forEach((name, i) => {
    if (i) row.append(element("span", "→", "connector"));
    const node = element("div", "", "node");
    const text = labels[i] || "无结果";
    node.append(element("span", name), element("strong", text));
    row.append(node);
  });
  return row;
}

function addChoices(row, path, entity, selected) {
  const group = element("div", "", "endpoint");
  group.append(element("span", "查看对应证据"));
  path.answers.forEach((answer) => {
    const choice = button(answer, () => {
      row.querySelector(".chain").replaceWith(chain(path, entity, answer));
      group.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === choice)));
    });
    choice.setAttribute("aria-pressed", String(answer === selected));
    group.append(choice);
  });
  row.append(group);
}

function route(path, entity, idx, paths) {
  const row = element("article", "", path.answers.length ? "route" : "route muted");
  const heading = element("div", "", "rowhead");
  const title = element("h3", "");
  title.append(element("span", String(idx + 1).padStart(2, "0"), "index"));
  title.append(path.roles.join(" → "));
  const detail = path.answers.length ? path.answers.length + " 个答案" : "无可达答案";
  heading.append(title, element("span", path.votes + " 票 · " + detail, "votes"));
  const selected = path.answers.find(a => !paths.some(p => p !== path && p.answers.includes(a))) ?? path.answers[0];
  row.append(heading, chain(path, entity, selected));
  if (path.answers.length > 1) addChoices(row, path, entity, selected);
  return row;
}

function answer(data, selection) {
  const active = data.paths.filter(p => p.answers.length);
  let reason = "图谱中只有一条候选路径能找到答案。";
  let headline = "可以回答";
  if (active.length > 1) reason = "不同路径得到的答案集合完全相同，无需追问。";
  if (selection) {
    headline = "已按选择回答";
    reason = "已限定为" + selection.roles.join(" → ") + "。";
  }
  const values = selection ? selection.answers : data.answer;
  panel.className = "";
  panel.append(element("h2", headline), element("div", values.join("、"), "answer"));
  panel.append(element("p", reason), element("p", "每个答案展示一条可以在图谱中核对的路径。", "detail"));
  if (selection) panel.append(button("重新选择路径", () => renderDecision(data), "back"));
}

function clarify(data) {
  panel.append(element("h2", "需要澄清"));
  const active = data.paths.filter(p => p.answers.length);
  const sameTarget = active.every(p => p.roles.at(-1) === active[0].roles.at(-1));
  const roles = [...new Set(active.map(p => p.roles[0]))];
  const prompt = sameTarget && roles.length > 1
    ? "你想查 " + data.topic + " 担任" + roles.join("还是") + "的作品？"
    : "不同路径查到的答案不一致。请选择你要问的关系。";
  panel.append(element("p", prompt));
  active.forEach((path) => {
    const choice = button(path.roles.join(" → "), () => renderDecision(data, path), "pick");
    choice.append(element("span", path.answers.join("、")));
    panel.append(choice);
  });
  panel.append(element("p", "训练中的多数票不能替你确定问题的含义。", "detail"));
}

function renderDecision(data, selection = null) {
  panel.replaceChildren(element("span", "判断结果", "eyebrow"));
  panel.className = "caution";
  if (selection || data.status === "agree") answer(data, selection);
  else if (data.status === "clarify") clarify(data);
  else {
    panel.append(element("h2", "暂不作答"));
    const msg = data.status === "unseen" ? "没有匹配的句式。请参考上方示例调整问法。" :
      "没有查到支持答案的完整路径。请检查方括号中的拼写或换一个实体。";
    panel.append(element("p", msg));
  }
}

function display(data) {
  byId("count").textContent = data.paths.length + " 条候选路径 · " + data.distinct + " 组非空答案";
  const paths = byId("paths");
  paths.replaceChildren(...data.paths.map((path, i) => route(path, data.topic, i, data.paths)));
  if (!data.paths.length) paths.append(element("p", "未在训练句式中找到完全匹配的问法。", "no-path"));
  renderDecision(data);
  byId("workspace").hidden = false;
}

function message(content) {
  byId("notice").textContent = content;
  byId("notice").hidden = !content;
  if (content) byId("workspace").hidden = true;
}

async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok && response.status !== 400) throw new Error("服务异常，状态码 " + response.status);
  const data = await response.json();
  if (data.error) throw new Error(data.error);
  return data;
}

function markExamples() {
  byId("examples").querySelectorAll("button").forEach(b => {
    b.setAttribute("aria-pressed", String(b.title === query.value));
  });
}

async function lookup(text) {
  const current = ++revision;
  query.value = text;
  markExamples();
  message("");
  try {
    const data = await getJSON("/ask?q=" + encodeURIComponent(text));
    if (current === revision) display(data);
  } catch (err) {
    if (current === revision) message(String(err instanceof Error ? err.message : err));
  }
}

async function init() {
  try {
    const examples = await getJSON("/examples");
    for (const q of examples) {
      const topic = q.slice(q.indexOf("[") + 1, q.indexOf("]"));
      const sample = button(topic, () => lookup(q));
      sample.title = q;
      byId("examples").append(sample);
    }
    byId("state").textContent = "本地图谱已连接";
    byId("state").className = "ready";
    await lookup(examples[0]);
  } catch (err) {
    byId("state").textContent = "未能连接";
    message("无法加载示例。" + String(err));
  }
}

byId("question").addEventListener("submit", e => {
  e.preventDefault();
  lookup(query.value);
});
query.addEventListener("input", () => {
  revision++;
  byId("workspace").hidden = true;
  markExamples();
  message("");
});
init();
