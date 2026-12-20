"use client";

import type { ReactNode } from "react";
import { MAX_GRAD_YEAR, MIN_GRAD_YEAR, type PlayerErrors, type PlayerForm } from "@/lib/playerInfo";

const inputStyle =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-slate-900 shadow-sm focus-visible:border-emerald-500 focus-visible:ring-4 focus-visible:ring-emerald-200 focus-visible:outline-none aria-invalid:border-red-500";

const YEARS = Array.from({ length: MAX_GRAD_YEAR - MIN_GRAD_YEAR + 1 }, (_, i) => String(MIN_GRAD_YEAR + i));

/** The id of each field's <input>, so the form can move focus to the first one with a problem. */
export function fieldId(prefix: string, field: keyof PlayerForm): string {
  return `${prefix}-${field}`;
}

type PlayerFieldsProps = {
  idPrefix: string;
  form: PlayerForm;
  errors: PlayerErrors;
  disabled: boolean;
  onChange: (field: keyof PlayerForm, value: string) => void;
};

/** Name, jersey number, position and class year for the title card. */
export function PlayerFields({ idPrefix, form, errors, disabled, onChange }: PlayerFieldsProps) {
  return (
    <fieldset disabled={disabled} className="grid gap-4 sm:grid-cols-2">
      <legend className="mb-2 font-semibold text-slate-900">Title card</legend>
      <Field
        id={fieldId(idPrefix, "name")}
        label="Your name"
        hint="Required. Up to 40 letters."
        error={errors.name}
        className="sm:col-span-2"
      >
        {(describedBy) => (
          <input
            id={fieldId(idPrefix, "name")}
            type="text"
            autoComplete="name"
            maxLength={40}
            required
            value={form.name}
            onChange={(e) => onChange("name", e.target.value)}
            aria-invalid={Boolean(errors.name)}
            aria-describedby={describedBy}
            className={inputStyle}
          />
        )}
      </Field>
      <Field id={fieldId(idPrefix, "number")} label="Jersey number" hint="Optional, up to 3 digits." error={errors.number}>
        {(describedBy) => (
          <input
            id={fieldId(idPrefix, "number")}
            type="text"
            inputMode="numeric"
            autoComplete="off"
            maxLength={3}
            placeholder="23"
            value={form.number}
            onChange={(e) => onChange("number", e.target.value)}
            aria-invalid={Boolean(errors.number)}
            aria-describedby={describedBy}
            className={inputStyle}
          />
        )}
      </Field>
      <Field id={fieldId(idPrefix, "position")} label="Position" hint="Optional, like Point Guard or G/F." error={errors.position}>
        {(describedBy) => (
          <input
            id={fieldId(idPrefix, "position")}
            type="text"
            autoComplete="off"
            maxLength={24}
            placeholder="Point Guard"
            value={form.position}
            onChange={(e) => onChange("position", e.target.value)}
            aria-invalid={Boolean(errors.position)}
            aria-describedby={describedBy}
            className={inputStyle}
          />
        )}
      </Field>
      <Field id={fieldId(idPrefix, "grad_year")} label="Class of" hint="Optional. Your graduation year." error={errors.grad_year}>
        {(describedBy) => (
          <select
            id={fieldId(idPrefix, "grad_year")}
            value={form.grad_year}
            onChange={(e) => onChange("grad_year", e.target.value)}
            aria-invalid={Boolean(errors.grad_year)}
            aria-describedby={describedBy}
            className={inputStyle}
          >
            <option value="">Not set</option>
            {YEARS.map((year) => (
              <option key={year} value={year}>
                {year}
              </option>
            ))}
          </select>
        )}
      </Field>
    </fieldset>
  );
}

type FieldProps = {
  id: string;
  label: string;
  hint: string;
  error?: string;
  className?: string;
  children: (describedBy: string) => ReactNode;
};

/** A label, the input, a hint, and (when there is one) the problem in red, all linked for screen readers. */
function Field({ id, label, hint, error, className = "", children }: FieldProps) {
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  return (
    <div className={`flex flex-col gap-1 ${className}`}>
      <label htmlFor={id} className="text-sm font-medium text-slate-800">
        {label}
      </label>
      {children(error ? `${errorId} ${hintId}` : hintId)}
      <p id={hintId} className="text-xs text-slate-500">
        {hint}
      </p>
      {error && (
        <p id={errorId} className="text-sm text-red-700">
          {error}
        </p>
      )}
    </div>
  );
}
