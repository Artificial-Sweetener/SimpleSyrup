// SimpleSyrup - workflow-focused ComfyUI extensions for image generation
// Copyright (C) 2026  Artificial Sweetener and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { SimpleSyrupSettings } from "./api";
import type { ComfyApp, Logger } from "./types";

export const SIMPLE_SYRUP_SETTING_ID = "SimpleSyrup.ShowDownloadableModels";
export const SIMPLE_SYRUP_SETTING_LABEL =
  "SimpleSyrup: Show downloadable models in loader dropdowns";
export const SIMPLE_SYRUP_SETTING_DESCRIPTION =
  "Show curated downloadable SAM, GroundingDINO, ViTMatte, WD14 tagger, and Ultralytics models in loader dropdowns.";

export interface GeneralSettingsContext {
  getSettings(): SimpleSyrupSettings;
  saveSettings(settings: SimpleSyrupSettings): Promise<SimpleSyrupSettings>;
  setSettings(settings: SimpleSyrupSettings): void;
  refreshModelChoices(): Promise<void>;
}

/**
 * Register the downloadable-models toggle backed by SimpleSyrup's settings file.
 *
 * Only a user change saves the backend setting and refreshes loader choices,
 * which also refreshes external LLM models; registration and re-assertions of
 * the saved value leave the backend, node definitions and provider untouched.
 */
export function registerDownloadableModelsSetting(
  app: ComfyApp,
  context: GeneralSettingsContext,
  logger: Logger
): void {
  const setting = app.ui.settings.addSetting({
    id: SIMPLE_SYRUP_SETTING_ID,
    name: SIMPLE_SYRUP_SETTING_LABEL,
    type: "boolean",
    defaultValue: context.getSettings().show_downloadable_models,
    tooltip: SIMPLE_SYRUP_SETTING_DESCRIPTION,
    onChange: async (value: boolean, previousValue: boolean | undefined) => {
      const previous = context.getSettings();
      // Comfy also calls onChange when it registers the setting, passing no
      // previous value; only a change away from the saved value is a user edit.
      if (previousValue === undefined || value === previous.show_downloadable_models) {
        return;
      }
      try {
        const saved = await context.saveSettings({
          ...previous,
          show_downloadable_models: value
        });
        context.setSettings(saved);
        setting.value = saved.show_downloadable_models;
      } catch (error) {
        logger.warn(
          "Could not save SimpleSyrup settings. The backend rejected the setting update.",
          error
        );
        setting.value = previous.show_downloadable_models;
        return;
      }

      try {
        await context.refreshModelChoices();
      } catch (error) {
        logger.warn(
          "Could not refresh Comfy loader model choices after saving SimpleSyrup settings.",
          error
        );
      }
    }
  });
  setting.value = context.getSettings().show_downloadable_models;
}
