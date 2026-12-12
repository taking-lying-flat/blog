---
name: blog-quick-publish
description: 按用户请求推送 taking-lying-flat/blog 的修改，确认该提交对应的 GitHub Pages 部署结果。
---

# 博客发布

1. 检查差异，按[仓库构建约定](../../../AGENTS.md#站点构建)验证。
2. 按用户授权提交、推送，核对远端提交 SHA。
3. 推送到 `main` 且命中[工作流路径条件](../../../.github/workflows/pages.yml)时，用 `gh run list --workflow pages.yml --commit <SHA>` 查找本次运行，再用 `gh run watch <ID> --exit-status` 确认构建和部署成功。
