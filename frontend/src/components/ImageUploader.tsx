import { useRef, useState } from "react";

interface Props {
  onSelect: (file: File) => void;
  disabled?: boolean;
}

const ACCEPT = "image/jpeg,image/png,image/jpg";

export default function ImageUploader({ onSelect, disabled }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (files: FileList | null) => {
    if (files && files[0]) onSelect(files[0]);
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (!disabled) handleFiles(e.dataTransfer.files);
      }}
      onClick={() => !disabled && inputRef.current?.click()}
      className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition-colors ${
        dragging ? "border-emerald-400 bg-emerald-50" : "border-slate-300 bg-white hover:border-slate-400"
      } ${disabled ? "cursor-not-allowed opacity-60" : ""}`}
    >
      <span className="text-3xl">📤</span>
      <p className="mt-2 text-sm font-medium text-slate-700">
        Drop a grain image here, or click to browse
      </p>
      <p className="mt-1 text-xs text-slate-400">JPG, JPEG or PNG</p>
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPT}
        className="hidden"
        onChange={(e) => handleFiles(e.target.files)}
        disabled={disabled}
      />
    </div>
  );
}
