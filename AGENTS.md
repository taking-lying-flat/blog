# 博客维护

## 全站规则

- 全站只维护桌面版，禁止手机端适配。首页、栏目页、文章页和 Digging 均不添加移动端专用模板、窄屏断点或设备判断
- 不写摘要、文章描述或栏目描述，不从正文自动提取或生成。Lake 和 `site/posts.ts` 不登记这些字段，页面不输出 `description`、`og:description` 或 `twitter:description`
- 列表点击标题直接进入全文，不添加摘要卡片或预览页。保留图片替代文字和图注

## 工作入口

- 文章正文、代码讲解、Lake 与资源：[博客写作](.agents/skills/blog-writing/SKILL.md)
- 排版修改、数值与检查：[博客排版](.agents/skills/blog-typography/SKILL.md)
- Digging 贡献统计：[开源贡献](.agents/skills/blog-contributions/SKILL.md)
- 推送与发布：[发布流程](.agents/skills/blog-quick-publish/SKILL.md)

## 站点构建

构建入口为 `site/build.ts`，文章登记在 `site/posts.ts`，浏览器入口为 `site/reader.ts`，共用样式在 `site/css/`。

各栏目的 Lake 正文直接放在对应目录下，分别为 `modeling/`、`infra/`、`rollouts/`、`diffusers/`、`upstream/` 和 `staging/`。`site/posts.ts` 中的分类名与目录名一致。

## 图片目录

- `assets/` 直接存放正文插图
- `assets/icons/` 存放论文标题里的机构和模型图标，目录复用标题中的 `.paper-logo`
- `assets/site/` 存放站点背景图、头像和页脚插画
- `assets/digging/` 存放 Digging 的图标和背景图

文章插图和图标以文件内容的 SHA-256 前 32 位加原扩展名命名，相同内容只保留一份。Lake 引用与仓库根目录下的路径一致，构建时保留目录结构。

## 变更与验证

全站[禁止任何形式的向前兼容和向后兼容](.agents/skills/blog-writing/SKILL.md#禁止兼容)。变更时一次性更新所有引用和调用方，删除旧实现。网址直接替换，不保留旧地址或重定向。文章只使用当前 Lake 格式，不提供 Markdown 导出。

页面、内容或构建器改动后，在仓库根目录运行 `npm --prefix site run build`，验证受影响的功能。仅整理仓库文档、技能或核对已发布样式时无需构建。

移动文章或清理图片时，另运行 `npm --prefix site run check:assets`，核对文章登记、资源引用、未使用图片和内容哈希。
