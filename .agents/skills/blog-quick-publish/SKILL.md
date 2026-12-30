---
name: blog-quick-publish
description: 按用户请求提交或推送 taking-lying-flat/blog 的修改，判断是否触发 GitHub Pages 并核对部署结果。
---

# 博客发布

发布前按[全站禁止兼容规则](../blog-writing/SKILL.md#禁止兼容)检查变更。禁止任何形式的向前兼容和向后兼容。核对源码和构建产物，确保旧约定、旧引用及兼容分支已清除。更换网址时还要确认 `site/dist/` 不再生成旧页面或跳转文件。

1. 用 `git status --short` 核对暂存区和工作区，只提交本次请求涉及的改动，保留其他改动及其暂存状态。按[仓库构建约定](../../../AGENTS.md#站点构建)验证。
2. 推送前记录远端分支的 SHA，核对待推送的提交范围。按用户授权推送后，确认远端分支指向目标提交。
3. 推送到 `main` 时，用 `git diff --name-only --no-renames <推送前SHA> <推送后SHA>` 核对整次推送涉及的路径。若未命中[工作流路径条件](../../../.github/workflows/pages.yml)（如仅修改技能），报告推送成功并跳过部署等待。
4. 命中发布条件时，用 `gh run list --workflow pages.yml --event push --commit <推送后SHA>` 定位本次运行，再用 `gh run watch <ID> --exit-status` 确认构建和部署成功。
5. 更换网址后，在线核对新地址直接返回 HTTP 200，旧地址直接返回 HTTP 404。检查时不跟随重定向。
