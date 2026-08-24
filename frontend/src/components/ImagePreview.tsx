interface Props {
  src: string;
  label: string;
}

export default function ImagePreview({ src, label }: Props) {
  return (
    <figure className="space-y-2">
      <img
        src={src}
        alt={label}
        className="aspect-square w-full rounded-lg border border-slate-200 object-cover"
      />
      <figcaption className="text-center text-xs font-medium text-slate-500">{label}</figcaption>
    </figure>
  );
}
