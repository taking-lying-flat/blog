---
name: blog-contributions
description: 维护 taking-lying-flat/blog 的 Keep Digging 开源项目、贡献数和更新时间。
---

# 开源贡献

数据在 `keep-digging/contributions.json`，页面由 `keep-digging/build.ts` 生成。

遵守[全站禁止兼容规则](../blog-writing/SKILL.md#禁止兼容)。变更数据结构时同步更新全部数据和构建代码，禁止旧字段别名、双读双写或回退解析。

- 按 `repo` 定位项目，将用户给定的数量写入 `count`，不自行改用 commit 或 PR 数
- 根字段为 `updatedAt`、`projects`；项目字段为 `name`、`repo`、`count`、`icon`、`updatedAt`，不自行增加字段
- 更新数量时同步项目与根级 `updatedAt`：项目用 UTC ISO 8601，根级用 `Asia/Shanghai` 日期；保留其他项目的时间
- 新增项目沿用现有结构，图标放 `keep-digging/assets/`，优先复用已有图标
- 按[仓库构建约定](../../../AGENTS.md#站点构建)验证，核对页面上的数量与排序
